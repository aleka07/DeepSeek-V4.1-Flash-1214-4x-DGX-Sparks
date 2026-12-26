// Rank 0's commands and what every rank runs alike (cmd.h).
#include <cstdlib>
#include "dspark/dspark.h"
#include "server/cmd.h"

#include <pthread.h>
#include <sched.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <deque>
#include <string>

#include <cuda_profiler_api.h>
#include <cuda_runtime.h>

#include "common/check.h"
#include "model/batch_cost.h"
#include "model/nvtx.h"
#include "model/spec_batch.h"
#include "server/copy.h"

namespace srv {

std::vector<double> g_t_wait, g_t_late, g_t_launch;

// ---- copy drafts (server/copy.h) --------------------------------------------------------------------
namespace {
CopyCorpus g_corpus[model::kMaxSlots];         // each slot's prompt, kept between requests
std::vector<int32_t> g_pred[model::kMaxSlots];  // each slot's prediction
// slot's copy state for a run from `token` at pos0: the sequence before it is the model's history of the slot
// (every rank holds it whole with DSGB10_COPY: serve sends the prompt from position 0)
bool copy_init(model::Model& m, int slot, int pos0, int32_t token, CopySrc& s) {
  const std::vector<int32_t>& h = m.history(slot);
  if (slot < 0 || slot >= model::kMaxSlots || pos0 < 1 || (int)h.size() < pos0) return false;
  g_corpus[slot].set(h.data(), pos0);
  s.init(&g_corpus[slot], h.data(), pos0, token, g_pred[slot]);
  return true;
}
}  // namespace

void set_prediction(int slot, const int32_t* t, int n) {
  if (slot < 0 || slot >= model::kMaxSlots) return;
  g_pred[slot].assign(t, t + std::max(0, n));
}

double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void pin_self(int cpu) {
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(cpu, &set);
  pthread_setaffinity_np(pthread_self(), sizeof set, &set);
}

Watchdog::Watchdog(int timeout_s, comm::Ring& ring) {
  th = std::thread([this, timeout_s, &ring] {
    while (!stop) {
      std::this_thread::sleep_for(std::chrono::milliseconds(500));
      const double t = started;
      if (t > 0 && now_s() - t > timeout_s) {
        std::fprintf(stderr, "watchdog: step running for %d s, aborting\n%s\n", timeout_s, ring.describe().c_str());
        std::fflush(stderr);
        _exit(3);
      }
    }
  });
}

Watchdog::~Watchdog() {
  stop = true;
  th.join();
}

void apply_state(model::Model& m, const StateOp& o) {
  switch (o.op) {
    case kStSave: m.state_save(o.h, o.a, o.b); break;
    case kStSnapEnd: m.state_snap_end(o.h, o.a); break;
    case kStLoad: m.state_load(o.h, o.a); break;
    case kStRestore: m.state_restore(o.h, o.a); break;
    case kStRestoreEnd: m.state_restore_end(o.h); break;
    case kStDrop: m.state_drop(o.h, o.a); break;
    case kStFree: m.state_free(o.h); break;
    case kStCopySnaps: m.state_copy_snaps(o.h, o.a, o.b); break;
    case kStTrimLive: m.state_trim_live(o.h, o.a, o.b); break;
    case kStDropSnap: m.state_drop_snap(o.h, o.a); break;
    case kStSnap: m.state_snap(o.h, o.a); break;
    case kStSpill: m.state_spill(o.h); break;
    case kStUnspill: m.state_unspill(o.h); break;
    case kStKeep: m.state_keep((uint64_t)(uint32_t)o.a | (uint64_t)(uint32_t)o.b << 32); break;
    default: die("state: unknown operation %d", o.op);
  }
}

void apply_ops(model::Model& m, const Cmd& c) {
  if (c.bind_slot >= 0) m.bind_blocks(c.blocks, c.live, c.bind_slot);
  if (c.slot >= 0) m.use_slot(c.slot);
  std::vector<int> pin;
  for (int i = 0; i < c.n_ops; ++i) {
    pin.push_back(c.ops[i].h);
    if (c.ops[i].op == kStCopySnaps) pin.push_back(c.ops[i].a);
  }
  if (c.handle >= 0) pin.push_back(c.handle);
  for (const int32_t h : c.live)
    if (h > 0) pin.push_back(h);
  m.state_pin(pin);
  for (int i = 0; i < c.n_ops; ++i) apply_state(m, c.ops[i]);
}

Cmd bcast(comm::Ring& ring, const Cmd& mine) {
  Cmd all[comm::kRanks];
  ring.allgather_host(&mine, all, sizeof(Cmd));
  return all[0];
}

void bcast_payload(comm::Ring& ring, void* data, size_t nbytes, int rank) {
  constexpr size_t kPiece = 65536;  // allgather_host's limit
  std::vector<uint8_t> all(comm::kRanks * kPiece), mine(kPiece);
  for (size_t off = 0; off < nbytes; off += kPiece) {
    const size_t n = std::min(kPiece, nbytes - off);
    if (rank == 0) std::memcpy(mine.data(), static_cast<uint8_t*>(data) + off, n);
    ring.allgather_host(mine.data(), all.data(), n);
    if (rank != 0) std::memcpy(static_cast<uint8_t*>(data) + off, all.data(), n);
  }
}

model::Ctl to_ctl(const Cmd& c) {
  model::Ctl t{};
  t.op = model::kOpStep;
  t.rows = c.rows;
  t.pos0 = c.pos0;
  t.flags = c.flags;
  std::memcpy(t.tokens, c.tokens, sizeof t.tokens);
  t.temperature = c.sp.temperature;
  t.seed = (uint32_t)c.sp.seed;
  return t;
}

uint64_t run_prefill(model::Model& m, const Cmd& c) {
  const std::vector<int> snaps(c.snaps, c.snaps + c.n_snaps);
  if (c.flags & kPfReplayOnly)
    return m.prefill_ced_replay(c.pos0, c.sp, c.handle, snaps, c.pf_lbeg, c.pf_lend);
  if (c.flags & kPfFresh) m.prefill_fresh();
  const uint64_t n =
      m.prefill(c.pos0, c.rows, (c.flags & kPfSample) ? &c.sp : nullptr, c.handle, snaps, (c.flags & kPfCed) != 0,
                c.pf_lbeg, c.pf_lend);
  if (c.next > 0) m.prefill_lookup(c.pos0 + c.rows, c.next);
  return n;
}

uint64_t run_rows(model::Model& m, const Cmd& c) {
  uint64_t n;
  if (m.spec()) {  // the rows go into the draft module's windows too
    model::SpecCfg sc;
    sc.max_drafts = 0;
    sc.pos_end = c.pos0 + c.rows + 1;
    sc.force = c.spec_force;
    std::copy(c.spec_probe, c.spec_probe + model::ops::kDrafts, sc.probe);
    n = m.launch_spec(c.rows, c.pos0, c.tokens, c.sp, sc);
  } else {
    n = m.launch(c.rows, c.pos0, c.tokens, c.sp);
  }
  for (int i = 0; i < c.n_snaps; ++i) m.state_snap(c.handle, c.snaps[i]);
  return n;
}

void SpecRate::add(const Cmd& c, int emitted, int rows) {
  constexpr double a = 1.0 / 16;
  if (c.spec_gate != model::ops::kGateThresh) {
    if (ms == 0) ms = c.spec_row_ms[0];
    tok += a * (emitted - tok);
    ms += a * (c.spec_row_ms[std::clamp(rows - 1, 0, model::ops::kDrafts)] - ms);
    return;
  }
  if (ms == 0) ms = c.spec_cost[0] + c.spec_cost[2];
  tok += a * (emitted - tok);
  ms += a * (c.spec_cost[0] + (rows - 1) * c.spec_cost[1] + c.spec_cost[2] - ms);
}

float SpecRate::thresh(const Cmd& c) const {
  if (c.spec_gate != model::ops::kGateThresh) return (float)(tok / (ms > 0 ? ms : c.spec_row_ms[0]));
  if (c.spec_thresh >= 0) return c.spec_thresh;
  const double m = ms > 0 ? ms : c.spec_cost[0] + c.spec_cost[2];
  return (float)(tok / m * c.spec_cost[1]);
}

namespace {

// decode_loop with DSpark (cmd.h)
// cs (copy drafts, decode_loop): the request's copy state, fed every token; once `enter` tokens in a row repeat a
// source the loop ends with kEndSwitch, as a stop does (the request goes on in copy steps)
DecodeEnd spec_loop(model::Model& m, const Cmd& c, Watchdog& wd, const OnSample& on, CopySrc* cs = nullptr,
                    int enter = 0, int enter_after = 0, const OnStepFlush& on_flush = nullptr) {
  constexpr int kD = model::ops::kDrafts;
  DecodeEnd e;
  e.written = c.pos0;
  // verify rows stay below pos_end: the tokens they emit stay within max_new and the context. As in
  // plain decode, the step after the last token still runs (up to `feed`), so the KV of every emitted
  // token is there for the session's next request.
  const int pos_end = (int)std::min<int64_t>(c.limit, (int64_t)c.pos0 + c.max_new);
  const int feed = std::min(pos_end, c.limit - 1);  // the last position a step may start at
  e.spec_tok = c.spec_tok, e.spec_ms = c.spec_ms;
  if (c.max_new < 1 || c.pos0 >= c.limit) {
    e.why = c.max_new < 1 ? kEndLength : kEndContext;
    return e;
  }
  SpecRate rate{c.spec_tok, c.spec_ms};
  static const int solo_net = std::getenv("DSGB10_SOLO_NET") ? std::atoi(std::getenv("DSGB10_SOLO_NET")) : 1;
  static const float solo_lam_scale =
      std::getenv("DSGB10_SOLO_LAMBDA_SCALE") ? (float)std::atof(std::getenv("DSGB10_SOLO_LAMBDA_SCALE")) : 0.95f;
  Cmd c_eff = c;
  if (solo_net > 0 && c_eff.spec_gate == model::ops::kGateThresh && c_eff.spec_thresh < 0) {
    c_eff.spec_gate = solo_net == 1 ? model::ops::kGateNet
                      : solo_net == 2 ? model::ops::kGateRatio
                                      : model::ops::kGateMarginal;
  }
  model::SpecCfg cfg;
  cfg.max_drafts = c_eff.spec_drafts;
  cfg.pos_end = pos_end;
  cfg.gate = c_eff.spec_gate;
  std::copy(c_eff.spec_row_ms, c_eff.spec_row_ms + model::ops::kDrafts + 1, cfg.step_ms);
  // c1fast: DSGB10_RELAX_THRESH=T: a greedy one-session decode verifies drafts while survival >= T (fixed), the gate
  // that pairs with DSGB10_RELAX's relaxed accept (sample.cu); sampled requests and batch steps keep the default gate
  static const float relax_thresh = [] {
    const char* v = getenv("DSGB10_RELAX_THRESH");
    return v ? (float)atof(v) : -1.f;
  }();
  const bool rgate = relax_thresh >= 0.f && !(c.sp.temperature > 0.f);
  // stack4: DSGB10_CF_ALPHA=A scales the one-session gate's threshold (the confidence MLP's calibration differs from the
  // shipped head's; a threshold only decides which drafts are verified, never a token)
  static const float cf_alpha = getenv("DSGB10_CF_ALPHA") ? (float)atof(getenv("DSGB10_CF_ALPHA")) : 1.f;
  auto gate_of = [&] {
    if (rgate) return relax_thresh;
    const float sc = c_eff.spec_gate == model::ops::kGateNet ? solo_lam_scale : cf_alpha;
    return rate.thresh(c_eff) * sc;
  };
  auto verify = [&](int bound) {
    WatchdogGuard wg(wd);
    cfg.thresh = gate_of();
    e.gate(cfg.thresh);
    return m.launch_verify(c.sp, cfg, std::min(bound, c.limit - 1));
  };
  std::vector<int32_t> toks{c.tokens[0]};  // tok_0, tok_1, ...: positions pos0, pos0 + 1, ...
  int next_snap = c.snap_every > 0 ? (c.pos0 / c.snap_every + 1) * c.snap_every : INT32_MAX;
  cfg.thresh = gate_of();
  e.gate(cfg.thresh);
  static FILE* const slog = [] {
    const char* v = getenv("DSGB10_STEP_LOG");
    return v && *v ? std::fopen(v, "a") : (FILE*)nullptr;
  }();
  static FILE* const mhf = [&] {  // stack4 (DSGB10_MH_DUMP=DIR on the rank that holds the pinned ring): DIR/mh.bin
    const char* v = getenv("DSGB10_MH_DUMP");
    if (!v || !*v || !m.mh_dump(0)) return (FILE*)nullptr;
    std::string p = v;
    if (p.rfind("~/", 0) == 0 && getenv("HOME")) p = std::string(getenv("HOME")) + p.substr(1);
    return std::fopen((p + "/mh.bin").c_str(), "ab");
  }();
  if (mhf) {
    const int32_t hd[4] = {-1, c.pos0, c.max_new, 0};
    std::fwrite(hd, 4, 4, mhf);
  }
  const int init_rows =
      (c.rows > 1 && c.rows <= model::kMaxSessRows && c.pos0 + c.rows <= pos_end) ? c.rows : 1;
  const bool init_ver = init_rows > 1;
  std::vector<int32_t> slog_in(c.tokens, c.tokens + init_rows);
  if (slog)
    std::fprintf(slog, "{\"req\":1,\"pos0\":%d,\"max_new\":%d,\"temp\":%.4f,\"top_p\":%.4f,\"seed\":%llu,\"n_top\":%d}\n",
                 c.pos0, c.max_new, c.sp.temperature, c.sp.top_p, (unsigned long long)c.sp.seed, c.sp.n_top);
  uint64_t first = 0;
  {
    WatchdogGuard wg(wd);
    first = m.launch_spec(init_rows, c.pos0, c.tokens, c.sp, cfg, init_ver);
  }
  static const bool pause_drain = [] {
    const char* v = getenv("DSGB10_PAUSE_DRAIN");
    return !v || std::atoi(v) != 0;
  }();
  int launched = 1, prev_rows = init_rows;
  const bool sw_on = cs && CopyKnobs::get().sw;  // copy drafts
  bool sw_wait = false;
  bool pause_pending = false;
  if (c.ahead && (c.max_steps <= 0 || launched < c.max_steps) && c.pos0 + init_rows <= feed)
    verify(c.pos0 + init_rows + kD), ++launched;
  for (int i = 0;; ++i) {
    wd.started = now_s();
    const model::SampleOut& o = m.wait(first + i);
    wd.started = 0;
    g_t_wait.push_back(now_s());
    if (i + 1 < launched) {
      WatchdogGuard wg(wd);
      m.engram_late(o.next_pos0, o.next_rows, o.next_tok);  // step i + 1's rows
    }
    if (mhf) {  // stack4: the step's rows of main_hidden
      const int32_t hd[4] = {i, o.pos0, o.step_rows, o.rows};
      std::fwrite(hd, 4, 4, mhf);
      std::fwrite(m.mh_dump(first + i), 2 * 15360, (size_t)std::max(0, std::min(o.step_rows, 8)), mhf);
    }
    if (slog) {  // stack4 (DSGB10_STEP_LOG, measurement only): every row's sample, the rejected rows' too
      std::fprintf(slog, "{\"i\":%d,\"p\":%d,\"R\":%d,\"n\":%d,\"in\":[", i, o.pos0, o.step_rows, o.rows);
      for (size_t j = 0; j < slog_in.size(); ++j) std::fprintf(slog, "%s%d", j ? "," : "", slog_in[j]);
      std::fprintf(slog, "],\"out\":[");
      for (int j = 0; j < o.step_rows; ++j) std::fprintf(slog, "%s%d", j ? "," : "", o.row[j].token);
      std::fprintf(slog, "],\"lp\":[");
      for (int j = 0; j < o.step_rows; ++j) std::fprintf(slog, "%s%.4f", j ? "," : "", o.row[j].logprob);
      std::fprintf(slog, "],\"np\":%d,\"nt\":[", o.next_pos0);
      for (int j = 0; j < o.next_rows; ++j) std::fprintf(slog, "%s%d", j ? "," : "", o.next_tok[j]);
      std::fprintf(slog, "],\"d\":[");
      for (int j = 0; j < kD; ++j) std::fprintf(slog, "%s%d", j ? "," : "", o.drafts[j]);
      std::fprintf(slog, "],\"s\":[");
      for (int j = 0; j < kD; ++j) std::fprintf(slog, "%s%.5f", j ? "," : "", o.survival[j]);
      std::fprintf(slog, "],\"c1\":[");
      for (int j = 0; j < kD; ++j) std::fprintf(slog, "%s%d", j ? "," : "", o.draft_c1[j]);
      std::fprintf(slog, "],\"c2\":[");
      for (int j = 0; j < kD; ++j) std::fprintf(slog, "%s%d", j ? "," : "", o.draft_c2[j]);
      std::fprintf(slog, "],\"v1\":[");
      for (int j = 0; j < kD; ++j) std::fprintf(slog, "%s%.4f", j ? "," : "", o.draft_v1[j]);
      std::fprintf(slog, "],\"v2\":[");
      for (int j = 0; j < kD; ++j) std::fprintf(slog, "%s%.4f", j ? "," : "", o.draft_v2[j]);
      std::fprintf(slog, "]");
      static const bool slog_cf = getenv("DSGB10_CF_MLP") != nullptr;
      if (slog_cf) {
        std::fprintf(slog, ",\"cf\":[");
        for (int j = 0; j < 31; ++j) std::fprintf(slog, "%s%.4f", j ? "," : "", o.cf[j]);
        std::fprintf(slog, "]");
      }
      if (c.sp.n_top > 0) {
        std::fprintf(slog, ",\"ti\":[");
        for (int j = 0; j < o.step_rows; ++j) {
          std::fprintf(slog, "%s[", j ? "," : "");
          for (int k = 0; k < c.sp.n_top; ++k) std::fprintf(slog, "%s%d", k ? "," : "", o.top_id[j][k]);
          std::fprintf(slog, "]");
        }
        std::fprintf(slog, "],\"tl\":[");
        for (int j = 0; j < o.step_rows; ++j) {
          std::fprintf(slog, "%s[", j ? "," : "");
          for (int k = 0; k < c.sp.n_top; ++k) std::fprintf(slog, "%s%.3f", k ? "," : "", o.top_lp[j][k] > -1e30f ? o.top_lp[j][k] : -99.f);
          std::fprintf(slog, "]");
        }
        std::fprintf(slog, "]");
      }
      std::fprintf(slog, "}\n");
      slog_in.assign(o.next_tok, o.next_tok + std::max(0, std::min<int>(o.next_rows, model::kMaxRows)));
    }
    g_t_late.push_back(now_s());
    e.written = std::max(e.written, o.pos0 + std::max(o.step_rows, o.rows + dspark::draft_rows()));  // blk7: the block's rows
    if (i > 0 || init_ver) {
      ++e.vsteps, e.verified += o.step_rows - 1, e.accepted += o.rows - 1;
      ++e.rows_hist[std::min(o.step_rows - 1, kD)];
    }
    if (i > 4)  // the step before (done; past the graphs' captures): its GPU time by its rows
      e.gpu_ms[prev_rows] += m.gpu_ms(first + i - 1), ++e.gpu_n[prev_rows];
    prev_rows = o.step_rows;
    rate.add(c_eff, o.rows, o.step_rows);
    e.spec_tok = rate.tok, e.spec_ms = rate.ms;
    // the tokens it emits, until a stop
    bool stop = false;
    int u = 0;
    for (int j = 0; j < o.rows && !stop; ++j) {
      if (o.row[j].flags & model::ops::kSampBad) {
        std::fprintf(stderr,
                     "ERROR: uncertified/numerical row detected on solo spec (flags=0x%x, pos=%d, T=%.3f, p=%.3f); "
                     "quarantining request\n",
                     o.row[j].flags, o.pos0 + j, c.sp.temperature, c.sp.top_p);
        stop = true, e.why = kEndNumerical;
        break;
      }
      const int32_t t = o.row[j].token;
      if (on) on(e.sampled, o, j);
      ++e.sampled, ++u;
      toks.push_back(t);
      if (cs) cs->feed(t);
      if (o.ctl & kCtlCancel) stop = true, e.why = kEndCancel;
      for (int k = 0; !stop && k < c.n_stop; ++k)
        if (t == c.stop[k]) stop = true, e.why = kEndStop;
      if (!stop && e.sampled >= c.max_new) stop = true, e.why = kEndLength;
    }
    if (on_flush) on_flush();
    const bool saw_pause = (o.ctl & kCtlPause) != 0;
    if (!stop && o.next_pos0 >= pos_end) stop = true, e.why = kEndContext;
    if (!stop && c.max_steps > 0 && i + 1 >= c.max_steps) stop = true, e.why = kEndPause;
    if (!stop && (pause_pending || saw_pause)) {
      if (pause_drain && i + 1 < launched) {
        pause_pending = true;
      } else {
        if (pause_pending) ++e.pause_drained;
        stop = true, e.why = kEndPause;
      }
    }
    if (!stop && !pause_pending && cs && e.sampled >= enter_after && cs->ready(enter)) {
      // copy drafts (DSGB10_COPY_SW): the step queued behind this one runs and its tokens count; the change comes after it
      // (if the source still matches then), with nothing queued
      if (sw_on && i + 1 < launched) sw_wait = true;
      else stop = true, e.why = kEndSwitch;
    } else {
      sw_wait = false;
    }
    // positions o.pos0 .. F hold their final KV; the history now ends at H (F + 1: the token after them,
    // whose KV the next step's first row makes)
    const int F = o.pos0 + o.rows - 1, H = o.pos0 + u;
    bool next_ran = false;
    // (copy drafts: not at a change of step kind: the other loop's first row is that token; not on planned pause)
    if (stop && i + 1 == launched && H > F && H <= feed && e.why != kEndPause && !(sw_on && e.why == kEndSwitch)) {  // the step that feeds the last token
      verify(H), ++launched;
      WatchdogGuard wg(wd);
      m.engram_late(o.next_pos0, o.next_rows, o.next_tok);
    }
    if (stop && i + 1 < launched) {  // the queued step still runs
      wd.started = now_s();
      const model::SampleOut& q = m.wait(first + i + 1);
      wd.started = 0;
      e.written = std::max(e.written, q.pos0 + std::max(q.step_rows, q.rows + kD));
      next_ran = true;
      if (e.why == kEndPause) ++e.pause_discarded;
    }
    const int kv_end = H <= F || next_ran ? H + 1 : F + 1;  // positions [pos0, kv_end) hold the history's KV
    for (; next_snap <= kv_end; next_snap += c.snap_every)  // window snapshots (the ring holds s - 128 .. s - 1)
      if (c.handle >= 0 && next_snap > c.pos0 && next_snap >= 128) m.state_snap(c.handle, next_snap);
    if (stop) {
      if (slog) std::fflush(slog);
      if (mhf) std::fflush(mhf);
      static const bool cert_log = getenv("DSGB10_CERT_CHECK") || getenv("DSGB10_CERT_LOG");
      if (uint32_t cs[8]; cert_log && m.cert_stats(cs)) {
        float ratio;
        std::memcpy(&ratio, &cs[4], 4);
        std::fprintf(stderr, "cert: steps %u, rows checked %u, mismatches %u, rows whose winner is on this rank or equal %u, "
                             "surviving CTAs %u (most in a step %u), largest |coarse - exact| / bound %.4f, forced steps %u\n",
                     cs[0], cs[1], cs[2], cs[7], cs[3], cs[5], ratio, cs[6]);
      }
      e.fed = kv_end - c.pos0;
      e.last = toks[e.fed - 1];
      if (e.why == kEndPause && !next_ran && o.next_rows > 1 && o.next_pos0 == H) {
        e.next_rows = std::min<int>(o.next_rows, model::ops::kSessTok);
        e.next_pos0 = o.next_pos0;
        std::copy(o.next_tok, o.next_tok + e.next_rows, e.next_tok);
      }
      return e;
    }
    if (i + 1 == launched) {  // not queued ahead: the rows are known now
      verify(o.next_pos0 + o.next_rows - 1), ++launched;
      WatchdogGuard wg(wd);
      m.engram_late(o.next_pos0, o.next_rows, o.next_tok);
    }
    // the step after it starts at most at next_pos0 + next_rows (every draft accepted)
    if (c.ahead && !sw_wait && !pause_pending && (c.max_steps <= 0 || launched < c.max_steps) && launched == i + 2 &&
        o.next_pos0 + o.next_rows <= feed)
      verify(o.next_pos0 + o.next_rows + kD), ++launched;
    g_t_launch.push_back(now_s());
  }
}

// decode_loop with DSpark and copy drafts (server/copy.h): the speculative loop while the reply is new text; once it
// repeats a source for CopyKnobs::enter tokens, batch spec steps of this one request (spec_batch_loop, solo), whose
// rows may be copy windows; back after CopyKnobs::exit steps without a copy. Each change ends one loop as a stop
// does and starts the other from the last token, as a request's slices do. One DecodeEnd for the whole run.
int g_bits_mode = 0;  // exact (DSGB10_BITS_LOG): 0 the speculative loop, 1 batch spec steps of one request (copy steps)
DecodeEnd copy_loop(model::Model& m, const Cmd& c, Watchdog& wd, const OnSample& on,
                    const OnStepFlush& on_flush = nullptr) {
  const CopyKnobs& kn = CopyKnobs::get();
  CopySrc cs;
  if (c.max_new < 1 || c.pos0 >= c.limit || !copy_init(m, m.slot(), c.pos0, c.tokens[0], cs))
    return spec_loop(m, c, wd, on, nullptr, 0, 0, on_flush);
  DecodeEnd tot;
  tot.written = c.pos0;
  tot.spec_tok = c.spec_tok, tot.spec_ms = c.spec_ms;
  Cmd cc = c;
  int32_t last = c.tokens[0];
  bool copy = kn.mintok <= 0 && cs.ready(kn.enter);
  int switches = 0, bsteps = 0, at0 = copy ? 0 : -1, src0 = cs.src, mlen0 = cs.mlen;
  int unprod = 0;  // copy drafts (DSGB10_COPY_SW): visits to copy steps in a row that ended with under kn.enter copied tokens
  for (bool first = true;; first = false) {
    const int base = tot.sampled;
    DecodeEnd e;
    if (!copy) {
      e = spec_loop(m, cc, wd, [&](int i, const model::SampleOut& o, int row) {
        last = o.row[row].token;
        if (on) on(base + i, o, row);
      }, &cs, kn.sw ? kn.enter << std::min(unprod, 3) : kn.enter, kn.mintok - base, on_flush);
    } else {
      g_bits_mode = 1;
      cs.visit0 = cs.acc;
      BatchEntry x;
      x.slot = m.slot(), x.handle = cc.handle, x.pos0 = cc.pos0, x.token = cc.tokens[0];
      x.max_new = cc.max_new, x.limit = cc.limit, x.snap_every = cc.snap_every;
      x.n_stop = cc.n_stop;
      std::copy(cc.stop, cc.stop + kMaxStop, x.stop);
      x.sp = cc.sp;
      x.spec_tok = cc.spec_tok, x.spec_ms = cc.spec_ms;
      Cmd cb = cc;
      cb.n = 1, cb.flags = 0;
      int i = 0;
      SpecBatchStats st;
      e = spec_batch_loop(m, cb, std::vector<BatchEntry>{x}, wd, [&](int, const model::SampleOut& o, int row) {
        last = o.row[row].token;
        if (on) on(base + i, o, row);
        ++i;
      }, &st, &cs, kn.exit, on_flush ? OnBatchFlush([&](int) { on_flush(); }) : OnBatchFlush())[0];
      for (int r = 0; r <= model::kMaxRows; ++r) e.gpu_ms[r] = st.gpu_ms[r], e.gpu_n[r] = st.gpu_n[r];
    }
    g_bits_mode = 0;
    if (copy) bsteps += e.vsteps;
    if (copy) unprod = cs.acc - cs.visit0 >= kn.enter ? 0 : unprod + 1;
    tot.sampled += e.sampled;
    tot.fed = cc.pos0 - c.pos0 + e.fed, tot.last = e.last, tot.why = e.why;
    tot.written = std::max(tot.written, e.written);
    tot.vsteps += e.vsteps, tot.verified += e.verified, tot.accepted += e.accepted;
    for (int r = 0; r <= model::ops::kDrafts; ++r) tot.rows_hist[r] += e.rows_hist[r];
    for (int r = 0; r <= model::kMaxRows; ++r) tot.gpu_ms[r] += e.gpu_ms[r], tot.gpu_n[r] += e.gpu_n[r];
    if (e.gate_n) {
      tot.gate_min = tot.gate_n ? std::min(tot.gate_min, e.gate_min) : e.gate_min;
      tot.gate_max = tot.gate_n ? std::max(tot.gate_max, e.gate_max) : e.gate_max;
      tot.gate_sum += e.gate_sum, tot.gate_n += e.gate_n;
    }
    tot.spec_tok = e.spec_tok, tot.spec_ms = e.spec_ms;
    (void)first;
    if (e.why != kEndSwitch) {
      if (!copy && e.next_rows > 1) {
        tot.next_rows = e.next_rows;
        tot.next_pos0 = e.next_pos0;
        std::copy(e.next_tok, e.next_tok + e.next_rows, tot.next_tok);
      }
      break;
    }
    if (tot.sampled >= c.max_new) {  // never: a loop ends with kEndLength first
      tot.why = kEndLength;
      break;
    }
    // the other kind of step, from the last token sampled (it goes in again when a step fed it already)
    if (cc.max_steps > 0) {
      const int used_steps = e.vsteps + (cc.rows > 1 ? 0 : 1);
      cc.max_steps -= std::max(1, used_steps);
      if (cc.max_steps <= 0) {
        tot.why = kEndPause;
        break;
      }
    }
    cc.pos0 = c.pos0 + tot.sampled, cc.rows = 1, cc.tokens[0] = last, cc.max_new = c.max_new - tot.sampled;
    cc.spec_tok = e.spec_tok, cc.spec_ms = e.spec_ms;
    copy = !copy, ++switches;
    if (copy && at0 < 0) at0 = tot.sampled, src0 = cs.src, mlen0 = cs.mlen;
    cs.idle = 0;
  }
  tot.copy_steps = cs.steps, tot.copy_rows = cs.rows, tot.copy_acc = cs.acc;
  if (kn.log && on)
    std::fprintf(stderr, "copy: one request: %d tokens, %d copy steps (%d whole), %d drafts, %d accepted, %d switches, %d "
                         "batch steps; first copy mode at token %d (source %d, %d matched), prompt %d\n",
                 tot.sampled, cs.steps, cs.whole, cs.rows, cs.acc, switches, bsteps, at0, src0, mlen0, c.pos0);
  return tot;
}

}  // namespace

DecodeEnd decode_loop(model::Model& m, const Cmd& c, Watchdog& wd, const OnSample& on0, const OnStepFlush& on_flush) {
  g_t_wait.clear(), g_t_late.clear(), g_t_launch.clear();
  // exact (DSGB10_BITS_LOG=FILE, measurement only, rank 0): every emitted token with the bits of its logit and of its
  // log-probability, and the step that computed it (mode, the step's rows, the row)
  static FILE* const blog = [] {
    const char* v = getenv("DSGB10_BITS_LOG");
    return v && *v ? std::fopen(v, "a") : (FILE*)nullptr;
  }();
  OnSample onb;
  if (blog && on0) {
    std::fprintf(blog, "# req pos0 %d max_new %d temp %.3f seed %llu\n", c.pos0, c.max_new, c.sp.temperature,
                 (unsigned long long)c.sp.seed);
    onb = [&](int i, const model::SampleOut& o, int row) {
      uint32_t vb, lb;
      std::memcpy(&vb, &o.row[row].value, 4), std::memcpy(&lb, &o.row[row].logprob, 4);
      std::fprintf(blog, "%d %d %08x %08x %d %d %d\n", i, o.row[row].token, vb, lb, g_bits_mode, o.step_rows, row);
      on0(i, o, row);
    };
  }
  const OnSample& on = blog && on0 ? onb : on0;
  struct BlogFlush {
    ~BlogFlush() { if (blog) std::fflush(blog); }
  } blog_flush;
  if (c.spec && CopyKnobs::get().on && m.spec_copy()) return copy_loop(m, c, wd, on, on_flush);
  if (c.spec) return spec_loop(m, c, wd, on, nullptr, 0, 0, on_flush);
  auto may_run = [&](int i) { return i <= c.max_new && c.pos0 + i < c.limit; };
  // a step at position pos; the window snapshot at pos first (the ring then holds pos - 128 .. pos - 1)
  auto launch = [&](int pos, const int32_t* tok) {
    if (c.snap_every > 0 && c.handle >= 0 && pos > c.pos0 && pos >= 128 && pos % c.snap_every == 0)
      m.state_snap(c.handle, pos);
    return m.launch(1, pos, tok, c.sp);
  };
  DecodeEnd e;
  if (c.max_new < 1 || !may_run(0)) {
    e.why = c.max_new < 1 ? kEndLength : kEndContext;
    e.written = c.pos0;
    return e;
  }
  const int32_t from_device = -1;
  const uint64_t first = launch(c.pos0, c.tokens);
  int launched = 1;
  if (c.ahead && may_run(1)) launch(c.pos0 + 1, &from_device), ++launched;
  int32_t fed = c.tokens[0];
  for (int i = 0;; ++i) {
    wd.started = now_s();
    const model::SampleOut& o = m.wait(first + i);
    wd.started = 0;
    g_t_wait.push_back(now_s());
    const uint32_t fl0 = o.row[0].flags;
    const bool bad_row = (fl0 & model::ops::kSampBad) != 0;
    const int32_t t = bad_row ? 0 : o.row[0].token;
    if (bad_row) {
      std::fprintf(stderr,
                   "ERROR: uncertified/numerical row detected on ordinary solo (flags=0x%x, pos=%d); quarantining request\n",
                   fl0, c.pos0 + i);
      if (c.ahead && i + 1 < launched) m.engram_late(c.pos0 + i + 1, 1, &t);
      g_t_late.push_back(now_s());
      e.why = kEndNumerical;
      if (i + 1 < launched) {
        wd.started = now_s();
        m.wait(first + i + 1);
        wd.started = 0;
        e.fed = i + 2, e.last = t;
      } else {
        e.fed = i + 1, e.last = fed;
      }
      e.written = c.pos0 + e.fed;
      return e;
    }
    if (on) on(i, o, 0);
    e.sampled = i + 1;
    if (!c.ahead && i + 1 <= c.max_new && may_run(i + 1)) {  // diagnostics: launch only now
      bool stop = (o.ctl & (kCtlCancel | kCtlPause)) != 0 || i + 1 >= c.max_new;
      for (int k = 0; k < c.n_stop; ++k) stop |= t == c.stop[k];
      if (!stop) launch(c.pos0 + i + 1, &t), ++launched;
    }
    if (c.ahead && i + 1 < launched) m.engram_late(c.pos0 + i + 1, 1, &t);  // step i + 1 feeds t
    g_t_late.push_back(now_s());
    bool stop = false;
    if (o.ctl & kCtlCancel) stop = true, e.why = kEndCancel;
    for (int k = 0; !stop && k < c.n_stop; ++k)
      if (t == c.stop[k]) stop = true, e.why = kEndStop;
    if (!stop && i + 1 >= c.max_new) stop = true, e.why = kEndLength;
    if (!stop && (o.ctl & kCtlPause)) stop = true, e.why = kEndPause;
    if (!stop && i + 1 >= launched) stop = true, e.why = kEndContext;
    if (stop) {
      if (i + 1 < launched) {  // the queued step: its KV counts, its sample does not
        wd.started = now_s();
        m.wait(first + i + 1);
        wd.started = 0;
        e.fed = i + 2, e.last = t;
      } else {
        e.fed = i + 1, e.last = fed;
      }
      e.written = c.pos0 + e.fed;
      return e;
    }
    fed = t;
    if (c.ahead && may_run(i + 2)) launch(c.pos0 + i + 2, &from_device), ++launched;
    g_t_launch.push_back(now_s());
  }
}

std::vector<BatchEnd> batch_loop(model::Model& m, const Cmd& c, const std::vector<BatchEntry>& e, Watchdog& wd,
                                 const OnBatch& on) {
  g_t_wait.clear(), g_t_late.clear(), g_t_launch.clear();
  const int n = (int)e.size(), slot0 = m.slot();
  std::vector<BatchEnd> end(n);
  // per entry: its steps launched, its row in the last step launched, sampling (live) or with its last
  // row still queued (ending)
  std::vector<int> launched(n, 0), last_row(n, -1);
  std::vector<char> live(n, 1), ending(n, 0);
  auto may_run = [&](int k, int j) { return j <= e[k].max_new && e[k].pos0 + j < e[k].limit; };
  std::vector<int> pin;
  for (const int32_t h : c.live)
    if (h > 0) pin.push_back(h);
  for (int k = 0; k < n; ++k) {
    if (e[k].handle >= 0) pin.push_back(e[k].handle);
    if (!may_run(k, 0)) live[k] = 0, end[k].why = e[k].max_new < 1 ? kEndLength : kEndContext;
  }
  m.state_pin(pin);  // the sessions' stored state, while snapshots make room
  struct Step {
    uint64_t id = 0;
    int R = 0;
    int ent[model::kMaxRows] = {};  // row r's entry
  };
  std::deque<Step> q;  // launched, not yet waited for
  // the next step of every session still decoding, a row each; its window snapshot first (the ring then
  // holds pos - 128 .. pos - 1)
  auto launch = [&] {
    model::Batch b;
    Step s;
    for (int k = 0; k < n; ++k) {
      const int j = launched[k];
      if (!live[k] || ending[k] || !may_run(k, j)) {
        last_row[k] = -1;
        continue;
      }
      const int r = b.R++, pos = e[k].pos0 + j;
      if (e[k].snap_every > 0 && e[k].handle >= 0 && j > 0 && pos >= 128 && pos % e[k].snap_every == 0) {
        m.use_slot(e[k].slot);
        m.state_snap(e[k].handle, pos);
      }
      b.tokens[r] = j == 0 ? e[k].token : -1 - last_row[k];  // the step before holds its row
      b.pos[r] = pos, b.slot[r] = e[k].slot, b.sess[r] = r, b.sp[r] = e[k].sp;
      s.ent[r] = k;
      last_row[k] = r;
      ++launched[k];
    }
    if (!b.R) return;
    b.nsess = s.R = b.R;
    s.id = m.launch_batch(b);
    q.push_back(s);
  };
  // entry k ends with why after its sample tok_{sampled}: its row in the step queued, if any, still runs
  auto stop = [&](int k, uint32_t why) {
    end[k].why = why;
    if (launched[k] > end[k].sampled) ending[k] = 1;
    else live[k] = 0, end[k].fed = launched[k];
  };
  launch();
  launch();  // queued behind the first, its tokens from the device
  while (!q.empty()) {
    const Step s = q.front();
    q.pop_front();
    wd.started = now_s();
    const model::SampleOut& o = m.wait(s.id);
    wd.started = 0;
    g_t_wait.push_back(now_s());
    std::vector<int> row_of(n, -1);  // entry -> its row in this step
    for (int r = 0; r < s.R; ++r) row_of[s.ent[r]] = r;
    if (!q.empty()) {  // the step queued behind this one feeds its samples: their Engram lookups
      const Step& nx = q.front();
      int32_t t[model::kMaxRows];
      for (int r = 0; r < nx.R; ++r) {
        const int sr = row_of[nx.ent[r]];
        const bool bad_r = (o.row[sr].flags & model::ops::kSampBad) != 0;
        t[r] = bad_r ? 0 : o.row[sr].token;
      }
      m.engram_late_batch(t);
    }
    g_t_late.push_back(now_s());
    for (int r = 0; r < s.R; ++r) {
      const int k = s.ent[r];
      BatchEnd& x = end[k];
      const bool bad_r = (o.row[r].flags & model::ops::kSampBad) != 0;
      if (ending[k]) {  // its row behind its end: the KV counts; the sample too on a pause, within max_new
        if (x.why == kEndPause && x.sampled < e[k].max_new && !bad_r) {
          if (on) on(k, o, r);
          ++x.sampled;
        } else if (bad_r) {
          std::fprintf(stderr,
                       "ERROR: uncertified/numerical row detected on ending batch entry %d (flags=0x%x); quarantining\n",
                       k, o.row[r].flags);
          x.why = kEndNumerical;
        }
        live[k] = 0, ending[k] = 0, x.fed = launched[k];
        continue;
      }
      if (bad_r) {
        std::fprintf(stderr,
                     "ERROR: uncertified/numerical row detected on ordinary batch entry %d (flags=0x%x); quarantining\n",
                     k, o.row[r].flags);
        stop(k, kEndNumerical);
        continue;
      }
      const int32_t t = o.row[r].token;
      if (on) on(k, o, r);
      ++x.sampled;
      if (o.ctl & (1u << e[k].slot)) stop(k, kEndCancel);
      else if (std::find(e[k].stop, e[k].stop + e[k].n_stop, t) != e[k].stop + e[k].n_stop) stop(k, kEndStop);
      else if (x.sampled >= e[k].max_new) stop(k, kEndLength);
      else if (o.ctl & kCtlPause) stop(k, kEndPause);           // one that ends here ends, not pauses
      else if (launched[k] <= x.sampled) stop(k, kEndContext);  // no room for its next step
    }
    if ((c.flags & kBatchSolo) && n > 1) {  // one session left decoding: it pauses, for the drafts
      int left = 0, k1 = -1;
      for (int k = 0; k < n; ++k)
        if (live[k] && !ending[k]) ++left, k1 = k;
      if (left == 1) stop(k1, kEndPause);
    }
    launch();
    g_t_launch.push_back(now_s());
  }
  m.use_slot(slot0);
  return end;
}

void bcast_tf(comm::Ring& ring, const Cmd& c, std::vector<BatchEntry>& e, std::vector<std::vector<int32_t>>& tokens,
              int rank) {
  if (rank != 0) e.assign(c.n, BatchEntry{}), tokens.assign(c.n, {});
  if (c.n < 1 || (int)e.size() != c.n || (int)tokens.size() != c.n) die("batch_tf: %d entries", c.n);
  bcast_payload(ring, e.data(), e.size() * sizeof(BatchEntry), rank);
  size_t total = 0;
  for (int k = 0; k < c.n; ++k) total += (size_t)std::max(0, e[k].max_new);
  std::vector<int32_t> all;
  if (rank == 0)
    for (const std::vector<int32_t>& t : tokens) all.insert(all.end(), t.begin(), t.end());
  else
    all.resize(total);
  if (all.size() != total) die("batch_tf: %zu tokens for %zu", all.size(), total);
  if (total) bcast_payload(ring, all.data(), total * 4, rank);
  if (rank != 0)
    for (int k = 0, off = 0; k < c.n; off += e[k].max_new, ++k)
      tokens[k].assign(all.begin() + off, all.begin() + off + std::max(0, e[k].max_new));
}

std::vector<float> batch_tf_loop(model::Model& m, const Cmd& c, const std::vector<BatchEntry>& e,
                                 const std::vector<std::vector<int32_t>>& tokens, Watchdog& wd, const OnBatch& on,
                                 model::Sink* sink) {
  const int n = (int)e.size(), G = c.rows;
  const int gmax = getenv("DSGB10_TF_SESSROWS") ? model::kMaxRows : model::kMaxSessRows;  // exact: a test of long runs
  if (n < 1 || n > model::ops::kMaxSess || G < 1 || G > gmax || (int)tokens.size() != n)
    die("batch_tf: %d entries, %d rows of each per step (1..%d)", n, G, gmax);
  for (int k = 0; k < n; ++k)
    if (e[k].max_new < 0 || (int)tokens[k].size() != e[k].max_new || e[k].pos0 < 0 ||
        e[k].pos0 + e[k].max_new > e[k].limit)
      die("batch_tf: entry %d: %d tokens at %d, limit %d", k, e[k].max_new, e[k].pos0, e[k].limit);
  std::vector<int> fed(n, 0);
  std::vector<float> ms;
  for (;;) {
    model::Batch b;
    int ent[model::kMaxRows] = {};  // row r's entry
    for (int k = 0; k < n; ++k) {
      const int rows = std::min(G, e[k].max_new - fed[k]);
      if (rows <= 0) continue;
      if (b.R + rows > model::kMaxRows) die("batch_tf: a step of more than %d rows", model::kMaxRows);
      const int s = b.nsess++;
      b.sp[s] = e[k].sp;
      for (int i = 0; i < rows; ++i) {
        const int r = b.R++;
        b.tokens[r] = tokens[k][fed[k] + i];
        b.pos[r] = e[k].pos0 + fed[k] + i;
        b.slot[r] = e[k].slot;
        b.sess[r] = s;
        ent[r] = k;
      }
      fed[k] += rows;
    }
    if (!b.R) break;
    b.flags = c.flags;
    b.sink = sink;
    wd.started = now_s();
    const model::SampleOut& o = m.wait(m.launch_batch(b));
    ms.push_back(m.last_gpu_ms());
    wd.started = 0;
    if (on)
      for (int r = 0; r < b.R; ++r) on(ent[r], o, r);
  }
  return ms;
}

// B3 (cmd.h): spec_loop's accounting per entry, over batch spec steps
std::vector<DecodeEnd> spec_batch_loop(model::Model& m, const Cmd& c, const std::vector<BatchEntry>& e, Watchdog& wd,
                                       const OnBatch& on, SpecBatchStats* st, CopySrc* ext, int solo,
                                       const OnBatchFlush& on_flush) {
  constexpr int kD = model::ops::kDrafts;
  g_t_wait.clear(), g_t_late.clear(), g_t_launch.clear();
  const int n = (int)e.size(), slot0 = m.slot();
  if (n < 1 || n > model::ops::kMaxSess || n > m.spec_batch_entries())
    die("spec batch: %d entries (the model takes %d)", n, m.spec_batch_entries());
  std::vector<DecodeEnd> end(n);
  SpecBatchStats stats;
  // per entry: the rows' bounds (spec_loop's pos_end and feed), live (not finished), ending (stopped, its
  // rows of one more step still to run: queued already (pend), or in the next step launched), the rows
  // of its next step as the last result chose them (nx), the drafts' rate, its history and snapshots
  std::vector<int> pos_end(n), feed(n), next_snap(n), F(n, 0), H(n, 0);
  std::vector<char> live(n, 1), ending(n, 0), pend(n, 0);
  std::vector<SpecRate> rate(n);
  std::vector<std::vector<int32_t>> toks(n);  // tok_0, tok_1, ..: positions pos0, pos0 + 1, ..
  struct Next {
    int rows = 1, pos0 = 0;
    int32_t tok[model::ops::kSessTok] = {};
  };
  std::vector<Next> nx(n);
  // copy drafts (server/copy.h): each entry's copy state (src[k], off: none), its rows in the newest step laid out
  // (run_rows: the one running), the steps launched (the windows' turn when more entries copy than a step has windows)
  const CopyKnobs& kn = CopyKnobs::get();
  const bool copy = kn.on && m.spec_copy();
  std::vector<CopySrc> own;
  std::vector<CopySrc*> src(n, nullptr);
  std::vector<int> run_rows(n, 1);
  int n_launch = 0;
  if (copy && ext) {
    src[0] = ext;
  } else if (copy && (n == 1 || kn.shared > 0)) {
    own.resize(n);
    for (int k = 0; k < n; ++k)
      if (e[k].max_new >= 1 && e[k].pos0 < e[k].limit && copy_init(m, e[k].slot, e[k].pos0, e[k].token, own[k])) src[k] = &own[k];
  }
  std::vector<int> pin;
  for (const int32_t h : c.live)
    if (h > 0) pin.push_back(h);
  bool any_resume = false;
  for (int k = 0; k < n; ++k) {
    const BatchEntry& x = e[k];
    DecodeEnd& d = end[k];
    d.written = x.pos0;
    d.spec_tok = x.spec_tok, d.spec_ms = x.spec_ms;
    rate[k] = SpecRate{x.spec_tok, x.spec_ms};
    pos_end[k] = (int)std::min<int64_t>(x.limit, (int64_t)x.pos0 + x.max_new);
    feed[k] = std::min(pos_end[k], x.limit - 1);
    toks[k].push_back(x.token);
    const int rr = (x.resume_rows > 1 && x.resume_rows <= model::ops::kSessTok &&
                    x.pos0 + x.resume_rows <= pos_end[k])
                       ? x.resume_rows
                       : 1;
    nx[k].rows = rr;
    nx[k].pos0 = x.pos0;
    if (rr > 1) {
      std::copy(x.resume_tokens, x.resume_tokens + rr, nx[k].tok);
      any_resume = true;
    } else {
      nx[k].tok[0] = x.token;
    }
    run_rows[k] = rr;
    next_snap[k] = x.snap_every > 0 ? (x.pos0 / x.snap_every + 1) * x.snap_every : INT32_MAX;
    if (x.handle >= 0) pin.push_back(x.handle);
    if (x.max_new < 1 || x.pos0 >= x.limit) live[k] = 0, d.why = x.max_new < 1 ? kEndLength : kEndContext;
  }
  m.state_pin(pin);  // the sessions' stored state, while snapshots make room
  // entry k's window snapshots up to kv_end (positions below it hold its history's KV; the ring holds
  // s - 128 .. s - 1), in its slot
  auto snaps = [&](int k, int kv_end) {
    for (; next_snap[k] <= kv_end; next_snap[k] += e[k].snap_every)
      if (e[k].handle >= 0 && next_snap[k] > e[k].pos0 && next_snap[k] >= 128) {
        m.use_slot(e[k].slot);
        m.state_snap(e[k].handle, next_snap[k]);
      }
  };
  // entry k is done: positions [pos0, kv_end) hold its history's KV
  auto finish = [&](int k, int kv_end) {
    live[k] = 0, ending[k] = 0, pend[k] = 0;
    end[k].fed = kv_end - e[k].pos0;
    end[k].last = toks[k][end[k].fed - 1];
  };
  struct Step {
    uint64_t id = 0;
    bool late = false;  // a verify step whose Engram lookups wait for its rows (engram_late_rows)
    char on[model::ops::kMaxSess] = {};
    bool copy = false;                     // copy drafts: it carries windows
    int rows[model::ops::kMaxSess] = {};   // each entry's rows as the host laid them out (0: not laid out)
    int ncopy[model::ops::kMaxSess] = {};  // of them, drafts from a copy window
    int launch_S = 0;                      // active session count at launch (for active-S EMA)
    bool ema_eligible = false;             // true when step has no KV-only retirees, copy windows, or 1-row bootstrap
  };
  std::deque<Step> q;  // launched, not yet waited for: the one running, then the one queued behind it
  auto on_now = [&](int k) { return live[k] && !(ending[k] && pend[k]); };
  // a verify step's rows, as the device lays them out (the entries on in order, each its nx), for its
  // Engram lookups: once the step before it has reported (nx), and before it is waited for
  auto late_rows = [&](Step& s) {
    WatchdogGuard wg(wd);
    int32_t t[model::kMaxRows], p[model::kMaxRows], sl[model::kMaxRows];
    int R = 0;
    if (s.copy) {  // the device's layout with the windows (spec_batch.h), by the same function
      static thread_local model::ops::SpecState ss[model::ops::kMaxSess];
      static thread_local model::ops::StepIn d;
      for (int k = 0; k < n; ++k) {
        ss[k].next_rows = nx[k].rows, ss[k].next_pos0 = nx[k].pos0;
        std::copy(nx[k].tok, nx[k].tok + model::ops::kSessTok, ss[k].next_tok);
      }
      R = m.spec_layout(s.id, ss, &d, s.ncopy);
      for (int r = 0; r < R; ++r) {
        const int k = d.sess[r];
        if (k < 0 || k >= n || !s.on[k]) die("spec batch: a copy step's row %d is entry %d's", r, k);
        t[r] = d.tokens[r], p[r] = d.pos[r], sl[r] = e[k].slot;
        ++s.rows[k];
      }
      for (int k = 0; k < n; ++k)
        if (s.on[k]) run_rows[k] = s.rows[k];
      m.engram_late_rows(R, t, p, sl);
      s.late = false;
      return;
    }
    for (int k = 0; k < n; ++k)
      if (s.on[k]) run_rows[k] = s.rows[k] = nx[k].rows;
    for (int k = 0; k < n; ++k) {
      if (!s.on[k]) continue;
      if (nx[k].rows < 1 || nx[k].rows > model::ops::kSessTok || R + nx[k].rows > model::kMaxRows)
        die("spec batch: entry %d brings %d rows to a step of %d", k, nx[k].rows, R);
      for (int j = 0; j < nx[k].rows; ++j, ++R) t[R] = nx[k].tok[j], p[R] = nx[k].pos0 + j, sl[R] = e[k].slot;
    }
    m.engram_late_rows(R, t, p, sl);
    s.late = false;
  };
  // A launch: the entries on (live, or ending with their rows still to run), each with the drafts' cap
  // by their count; the first step given (one row per entry), the others verify steps (the rows the step
  // before chose), bound by their rows' last position at most: queued ahead, every draft of the step
  // before accepted and kD more rows after them.
  // Persist deterministic aggregate rate estimates across woven resumes (keyed by active session count S).
  // Updated identically on all 4 ranks from deterministic step counts and model::kBatchCostUsV7.
  static double g_btok[model::ops::kMaxSess + 1] = {};
  static double g_bms[model::ops::kMaxSess + 1] = {};
  auto launch = [&](bool given, bool ahead) {
    model::SpecBatch b;
    Step s;
    int S = 0, act_live = 0, bound = 0, lim = INT32_MAX;
    for (int k = 0; k < n; ++k) {
      if (on_now(k)) {
        ++S;
        if (!ending[k]) ++act_live;
      }
    }
    // night T2/T4 (DSGB10_BUDGET=1): every entry may draft up to the rows left after one per entry, and the
    // device's gate keeps the step within kMaxRows by survival across the entries (lossless)
    static const bool budget = getenv("DSGB10_BUDGET") && atoi(getenv("DSGB10_BUDGET")) > 0;
    // wide64: with DSGB10_WIDE (the model's spec_batch_rows() > 16), steps of at least DSGB10_WIDE_S entries (6) may
    // reach those rows; fewer entries keep the 16-row steps
    static const int wide_s = getenv("DSGB10_WIDE_S") ? atoi(getenv("DSGB10_WIDE_S")) : 6;
    const int rows_cap = S >= wide_s ? m.spec_batch_rows() : model::kDecodeRows;
    const int kDb = dspark::draft_rows_batch();  // blk7: the batch passes' rows
    const int cap = !S ? 0 : budget ? std::min({kDb, c.spec_drafts, rows_cap - S})
                                    : std::min({kDb, c.spec_drafts, (rows_cap - S) / S});
    b.budget = budget ? rows_cap : 0;
    b.n = n;
    b.cfg.max_drafts = std::max(0, std::min(kD, c.spec_drafts));
    b.cfg.gate = c.spec_gate;
    std::copy(c.spec_row_ms, c.spec_row_ms + kD + 1, b.cfg.step_ms);
    // v7 Bet 1: unified nonlinear S=2..16 & Wide64 allocator (DSGB10_BATCH_ALLOC_V7=1 default; 0 reverts to v6 S<=5).
    static const bool alloc_v7 = !getenv("DSGB10_BATCH_ALLOC_V7") || atoi(getenv("DSGB10_BATCH_ALLOC_V7")) != 0;
    static const int batch_global = getenv("DSGB10_BATCH_GLOBAL") ? atoi(getenv("DSGB10_BATCH_GLOBAL")) : 2;
    static const double batch_lam_scale = getenv("DSGB10_BATCH_LAM_SCALE") ? atof(getenv("DSGB10_BATCH_LAM_SCALE")) : 1.0;
    static const bool batch_gate = !getenv("DSGB10_BATCH_GATE") || atoi(getenv("DSGB10_BATCH_GATE")) != 0;
    static const double batch_dc = getenv("DSGB10_BATCH_DC") ? atof(getenv("DSGB10_BATCH_DC")) : 2.5;
    const int S_idx = std::clamp(S, 1, (int)model::ops::kMaxSess);
    const double btok_s = g_btok[S_idx];
    const double bms_s = g_bms[S_idx];
    const int r_seed = std::min(rows_cap, std::max(S_idx, (int)(S_idx * 2)));
    const int b_seed = model::ops::spec_body(r_seed) + 1;
    const double init_ms = (double)model::kBatchCostUsV7[S_idx][b_seed] / 1000.0;
    const double cur_lam = bms_s > 0.0 ? (btok_s / bms_s) : ((S_idx * 1.6) / std::max(1.0, init_ms));
    const float agg_thresh =
        (batch_gate && S >= 2) ? std::clamp((float)(cur_lam * batch_dc), 0.18f, 0.72f) : 0.f;
    const bool use_global =
        batch_global > 0 && budget && S >= 2 && !(c.spec_thresh >= 0.f) &&
        (alloc_v7 || (S <= 5 && rows_cap <= model::kDecodeRows));
    if (use_global) {
      b.global_r16 = batch_global;
      const double lam_eff = std::clamp(cur_lam * batch_lam_scale, 0.02, 0.60);
      b.lambda_q = (uint32_t)(lam_eff * 1000000.0 + 0.5);
      const uint32_t max_us = alloc_v7 ? model::batch_max_step_us(S_idx) : 0u;
      b.allowed_mask = model::batch_allowed_mask(S_idx, rows_cap, max_us);
      std::memcpy(b.cost_us, model::kBatchCostUsV7[S_idx], sizeof(b.cost_us));
    }
    for (int k = 0; k < n; ++k) {
      b.on[k] = s.on[k] = on_now(k) ? 1 : 0;
      b.slot[k] = e[k].slot, b.sp[k] = e[k].sp, b.cap[k] = cap, b.pos_end[k] = pos_end[k];
      b.token[k] = nx[k].tok[0], b.pos0[k] = nx[k].pos0;
      if (given && any_resume) {
        b.verify = true;
        b.rows[k] = nx[k].rows;
        std::copy(nx[k].tok, nx[k].tok + nx[k].rows, b.rtok[k]);
      }
      b.cfg.pos_end = std::max(b.cfg.pos_end, pos_end[k]);
      if (!b.on[k]) continue;
      b.thresh[k] = (batch_gate && S >= 2 && !(c.spec_thresh >= 0.f)) ? agg_thresh : rate[k].thresh(c);
      end[k].gate(b.thresh[k]);
      bound = std::max(bound, ahead ? nx[k].pos0 + run_rows[k] + kD : nx[k].pos0 + nx[k].rows - 1);
      lim = std::min(lim, e[k].limit);
      if (ending[k]) pend[k] = 1;
    }
    // copy drafts: a window for each entry whose reply repeats a source (at most kCopyWin a step, in turns). Its
    // first token is the entry's last real one (nx's, at nx.pos0); then what the source predicts after it: the rows
    // of the step running (run_rows: all may be accepted) and this step's drafts.
    if (copy && !given && (S == 1 || kn.shared > 0)) {  // DSGB10_COPY_SHARED=0 keeps shared steps as they are
      int cand[model::ops::kMaxSess], nc = 0;
      for (int j = 0; j < n; ++j) {
        const int k = (j + n_launch) % n;
        if (b.on[k] && !ending[k] && src[k] && src[k]->ready(kn.match) && (ext || end[k].sampled >= kn.mintok)) cand[nc++] = k;
      }
      nc = std::min(nc, (int)model::ops::kCopyWin);
      const int rows_all = std::min(S == 1 ? kn.rows : kn.shared, m.spec_batch_rows());
      b.copy_cap = rows_all;
      int off = 0, nw = 0;
      for (int j = 0; j < nc; ++j) {
        const int k = cand[j];
        const int width = std::min(src[k]->width, std::max(1, (rows_all - S) / nc));
        const int a = ahead ? run_rows[k] : 0;
        const int room = model::ops::kCopyTok / nc;
        const int want = std::min(1 + a + width, room);
        b.copy_tok[off] = nx[k].tok[0];
        const int got = 1 + src[k]->window(b.copy_tok + off + 1, want - 1);
        if (got < 2 + a) continue;  // nothing past the step running
        b.copy[nw++] = model::ops::CopyWin{k, nx[k].pos0, off, got, width, kn.mode};
        off += got;
        bound = std::max(bound, nx[k].pos0 + a + width);
      }
      for (int w = nw; w < model::ops::kCopyWin; ++w) b.copy[w].ent = -1, b.copy[w].n = 0;
      b.copy_on = s.copy = nw > 0;
    }
    ++n_launch;
    b.pos_bound = std::min(bound, lim - 1);
    {
      WatchdogGuard wg(wd);
      s.id = given ? m.launch_spec_batch(b) : m.launch_verify_batch(b);
    }
    s.launch_S = S;
    s.ema_eligible = (!given || any_resume) && !s.copy && (act_live == S) && S >= 2;
    s.late = !given;  // a given step's rows are the host's: launch_spec_batch looked them up
    q.push_back(s);
  };
  // the next step may be queued before the one running ends when every entry decoding fits it: its
  // rows start at most where the running step's end (every draft accepted), at or below feed
  auto fits = [&] {
    int any = 0;
    for (int k = 0; k < n; ++k) {
      if (!live[k] || ending[k]) continue;
      if (nx[k].pos0 + run_rows[k] > feed[k]) return false;
      ++any;
    }
    return any > 0;
  };
  bool any_live = false;
  for (int k = 0; k < n; ++k) any_live |= live[k] != 0;
  if (any_live) {
    launch(true, false);
    if (c.ahead && (c.max_steps <= 0 || n_launch < c.max_steps) && fits()) launch(false, true);
  }
  static const bool pause_drain = [] {
    const char* v = getenv("DSGB10_PAUSE_DRAIN");
    return !v || std::atoi(v) != 0;
  }();
  uint64_t prev_id = 0;
  int prev_R = 0;
  bool sw_exit = false;        // copy drafts: the entry leaves for the speculative loop after the step queued
  bool solo_pending = false;   // kBatchSolo: 1 survivor left while a step is queued; publish it before pausing
  bool pause_pending = false;  // kCtlPause: drain already-queued step productively before pausing survivors
  for (int i = 0; !q.empty(); ++i) {
    const Step s = q.front();
    q.pop_front();
    wd.started = now_s();
    const model::SampleOut& o = m.wait(s.id);
    wd.started = 0;
    g_t_wait.push_back(now_s());
    for (int k = 0; k < n; ++k) {  // each entry's next rows, the device's choice
      if (!s.on[k]) continue;
      nx[k].rows = o.next_srows[k], nx[k].pos0 = o.next_spos0[k];
      std::copy(o.next_stok[k], o.next_stok[k] + model::ops::kSessTok, nx[k].tok);
    }
    if (!q.empty() && q.front().late) late_rows(q.front());  // the step queued ahead: its rows are known now
    g_t_late.push_back(now_s());
    static const bool weave_timing =
        std::getenv("DSGB10_WEAVE_TIMING") && std::atoi(std::getenv("DSGB10_WEAVE_TIMING")) != 0;
    if (i > 4 || (weave_timing && i >= 1))  // the step before (done; past wait): its GPU time by its rows
      stats.gpu_ms[std::min(prev_R, model::kMaxRows)] += m.gpu_ms(prev_id), ++stats.gpu_n[std::min(prev_R, model::kMaxRows)];
    prev_id = s.id, prev_R = o.step_rows;
    ++stats.steps, stats.rows += o.step_rows;
    if (s.ema_eligible && s.launch_S >= 2) {
      int act_s = 0, step_emit = 0;
      for (int k = 0; k < n; ++k)
        if (s.on[k] && !ending[k]) ++act_s, step_emit += o.sess_rows[k];
      if (act_s == s.launch_S && o.step_rows >= 1 && o.step_rows <= model::kMaxRows) {
        const int S_idx = std::clamp(act_s, 1, (int)model::ops::kMaxSess);
        const int b_idx = model::ops::spec_body(o.step_rows) + 1;
        const double est_ms = (double)model::kBatchCostUsV7[S_idx][b_idx] / 1000.0;
        double& btok_s = g_btok[S_idx];
        double& bms_s = g_bms[S_idx];
        if (bms_s == 0.0) {
          btok_s = (double)step_emit;
          bms_s = est_ms;
        } else {
          constexpr double a = 1.0 / 16.0;
          btok_s += a * ((double)step_emit - btok_s);
          bms_s += a * (est_ms - bms_s);
        }
      }
    }
    for (int k = 0; k < n; ++k) {
      if (!s.on[k]) continue;
      DecodeEnd& d = end[k];
      const int p0 = o.sess_pos0[k], sr = o.sess_step_rows[k], er = o.sess_rows[k], r0 = o.sess_row0[k];
      if (sr < 1 || er < 1 || er > sr || r0 < 0 || r0 + sr > o.step_rows)
        die("spec batch: entry %d: rows %d (%d emitted) from row %d of %d", k, sr, er, r0, o.step_rows);
      if (s.copy && s.rows[k] && s.rows[k] != sr)  // the host's layout is the device's (the Engram lookups were the rows')
        die("spec batch: entry %d: %d rows on the device, %d laid out here (%d from a copy window)", k, sr, s.rows[k],
            s.ncopy[k]);
      d.written = std::max(d.written, p0 + std::max(sr, er + dspark::draft_rows_batch()));  // blk7
      if (ending[k]) {  // its rows behind its end: their KV counts, their tokens do not
        if (d.why == kEndPause) ++stats.pause_discarded;
        else ++stats.kv_retire;
        snaps(k, H[k] + 1);
        finish(k, H[k] + 1);
        continue;
      }
      if (i > 0 || (any_resume && e[k].resume_rows > 1)) {
        ++d.vsteps, d.verified += sr - 1, d.accepted += er - 1;
        ++d.rows_hist[std::min(sr - 1, kD)];
      }
      if (s.ncopy[k] > 0) {  // a copy step: its width from here on; the drafts' rate is the draft module's alone
        src[k]->copied(sr - 1, er - 1, std::max(1, std::min(kn.rows, m.spec_batch_rows()) - 1));
        ++d.copy_steps, d.copy_rows += sr - 1, d.copy_acc += er - 1;
      } else {
        rate[k].add(c, er, sr);
        if (src[k]) ++src[k]->idle;
      }
      d.spec_tok = rate[k].tok, d.spec_ms = rate[k].ms;
      // the tokens it emits, until a stop
      bool stop = false;
      int u = 0;
      for (int j = 0; j < er && !stop; ++j) {
        const int r = r0 + j;
        if (o.row[r].flags & model::ops::kSampBad) {
          std::fprintf(stderr,
                       "ERROR: uncertified/numerical row detected on batch spec entry %d (flags=0x%x, pos=%d, T=%.3f, p=%.3f); "
                       "quarantining request\n",
                       k, o.row[r].flags, p0 + j, e[k].sp.temperature, e[k].sp.top_p);
          stop = true, d.why = kEndNumerical;
          break;
        }
        const int32_t t = o.row[r].token;
        if (on) on(k, o, r);
        ++d.sampled, ++u, ++stats.emitted;
        toks[k].push_back(t);
        if (src[k]) src[k]->feed(t);
        if (solo ? (o.ctl & kCtlCancel) != 0 : (o.ctl & (1u << e[k].slot)) != 0) stop = true, d.why = kEndCancel;
        for (int q2 = 0; !stop && q2 < e[k].n_stop; ++q2)
          if (t == e[k].stop[q2]) stop = true, d.why = kEndStop;
        if (!stop && d.sampled >= e[k].max_new) stop = true, d.why = kEndLength;
      }
      if (on_flush) on_flush(k);
      const bool saw_pause = (o.ctl & kCtlPause) != 0;
      if (!stop && nx[k].pos0 >= pos_end[k]) stop = true, d.why = kEndContext;
      if (!stop && c.max_steps > 0 && i + 1 >= c.max_steps) stop = true, d.why = kEndPause;
      if (!stop && (pause_pending || saw_pause)) {
        if (pause_drain && !q.empty() && q.front().on[k]) {
          pause_pending = true;
        } else {
          if (pause_pending) ++stats.pause_drained;
          stop = true, d.why = kEndPause;
        }
      }
      // positions p0 .. F hold their final KV; the history now ends at H
      F[k] = p0 + er - 1, H[k] = p0 + u;
      if (!stop) {
        snaps(k, H[k]);
        continue;
      }
      ending[k] = 1;
      if (!q.empty() && q.front().on[k]) {  // its rows in the step queued still run: the KV of its last token too
        pend[k] = 1;
      } else if (H[k] > F[k] && H[k] <= feed[k] && d.why != kEndPause) {  // the next step launched feeds its last token
        pend[k] = 0;
      } else {
        if (d.why == kEndPause && nx[k].rows > 1 && nx[k].pos0 == H[k]) {
          d.next_rows = std::min<int>(nx[k].rows, model::ops::kSessTok);
          d.next_pos0 = nx[k].pos0;
          std::copy(nx[k].tok, nx[k].tok + d.next_rows, d.next_tok);
        }
        const int kv_end = H[k] <= F[k] ? H[k] + 1 : F[k] + 1;
        snaps(k, kv_end);
        finish(k, kv_end);
      }
    }
    // copy drafts, one request alone (decode_loop): `solo` steps without a copy, and no source in sight: it goes on
    // in the speculative loop
    // copy drafts (DSGB10_COPY_SW): a visit that has not had kn.enter copied tokens accepted leaves at its first step without
    // a copy; and the change waits for the step queued (its tokens count), then ends with nothing queued
    bool sw_now = solo > 0 && n == 1 && !pause_pending && live[0] && !ending[0] && src[0] && !src[0]->ready(kn.match) &&
                  src[0]->idle >= (kn.sw && src[0]->acc - src[0]->visit0 < kn.enter ? 1 : solo);
    sw_exit = false;
    if (sw_now && kn.sw && !q.empty() && q.front().on[0]) sw_exit = true, sw_now = false;
    if (sw_now) {
      end[0].why = kEndSwitch;
      ending[0] = 1;
      if (!q.empty() && q.front().on[0]) {
        pend[0] = 1;
      } else {
        const int kv_end = H[0] <= F[0] ? H[0] + 1 : F[0] + 1;
        snaps(0, kv_end);
        finish(0, kv_end);
      }
    }
    solo_pending = false;
    if ((c.flags & kBatchSolo) && n > 1 && !pause_pending) {  // one entry left decoding: it pauses, to go on alone
      int left = 0, k1 = -1;
      for (int k = 0; k < n; ++k)
        if (live[k] && !ending[k]) ++left, k1 = k;
      if (left == 1) {
        if (!q.empty() && q.front().on[k1]) {
          // Productive drain: suppress new ahead launches, publish the queued step's verified tokens next
          // iteration, then pause with a fresh continuation instead of discarding the queued step.
          solo_pending = true;
        } else {
          end[k1].why = kEndPause;
          ending[k1] = 1;
          if (nx[k1].rows > 1 && nx[k1].pos0 == H[k1]) {
            end[k1].next_rows = std::min<int>(nx[k1].rows, model::ops::kSessTok);
            end[k1].next_pos0 = nx[k1].pos0;
            std::copy(nx[k1].tok, nx[k1].tok + end[k1].next_rows, end[k1].next_tok);
          }
          const int kv_end = H[k1] <= F[k1] ? H[k1] + 1 : F[k1] + 1;
          snaps(k1, kv_end);
          finish(k1, kv_end);
        }
      }
    }
    bool any = false;
    for (int k = 0; k < n; ++k) any |= on_now(k);
    if (q.empty() && any) {  // not queued ahead: the rows are known now, its lookups go at once
      launch(false, false);
      late_rows(q.back());
    }
    if (c.ahead && !sw_exit && !solo_pending && !pause_pending && (c.max_steps <= 0 || n_launch < c.max_steps) &&
        q.size() == 1 && fits())
      launch(false, true);
    g_t_launch.push_back(now_s());
  }
  m.use_slot(slot0);
  if (st) *st = stats;
  if (copy && kn.log && on && !solo)
    for (int k = 0; k < n; ++k)
      if (src[k] && src[k]->steps)
        std::fprintf(stderr, "copy: entry %d of %d (slot %d): %d tokens, %d copy steps (%d whole), %d drafts, %d accepted\n",
                     k, n, e[k].slot, end[k].sampled, src[k]->steps, src[k]->whole, src[k]->rows, src[k]->acc);
  return end;
}

void follow(model::Model& m, comm::Ring& ring, Watchdog& wd, int rank) {
  bool prof = false;
  int32_t sampled[model::kMaxRows];
  for (;;) {
    const Cmd c = bcast(ring, Cmd{});
    if (c.op == kCmdStop) break;
    NVTX_RANGE("cmd %d pos0 %d rows %d n %d", c.op, c.pos0, c.rows, c.n);
    if ((c.flags & model::kFlagProfile) && !prof) {
      CUDA_CHECK(cudaProfilerStart());
      prof = true;
    }
    apply_ops(m, c);         // first, whatever the command
    (void)m.state_evicted();  // rank 0's server keeps track of the sessions
    if (c.op == kCmdStep) {
      wd.started = now_s();
      m.step(to_ctl(c), sampled, nullptr);
      wd.started = 0;
    } else if (c.op == kCmdDecode) {
      decode_loop(m, c, wd, nullptr);
    } else if (c.op == kCmdBatch || c.op == kCmdSpecBatch) {
      std::vector<BatchEntry> e(c.n);
      bcast_payload(ring, e.data(), e.size() * sizeof(BatchEntry), rank);
      if (c.op == kCmdSpecBatch) spec_batch_loop(m, c, e, wd, nullptr);
      else batch_loop(m, c, e, wd, nullptr);
    } else if (c.op == kCmdBatchTf) {
      std::vector<BatchEntry> e;
      std::vector<std::vector<int32_t>> t;
      bcast_tf(ring, c, e, t, rank);
      batch_tf_loop(m, c, e, t, wd, nullptr);
    } else if (c.op == kCmdTokens) {
      std::vector<int32_t> t(c.n);
      bcast_payload(ring, t.data(), t.size() * 4, rank);
      if (c.delta) {  // copy drafts (DSGB10_COPY_DELTA): this rank's history below pos0 is rank 0's, or the matchers part
        const std::vector<int32_t>& hh = m.history(c.slot);
        if ((int)hh.size() < c.pos0 || copy_hist_hash(hh.data(), c.pos0) != c.hist_hash)
          die("copy delta: rank %d's history of slot %d (%zu tokens) is not rank 0's below %d", rank, c.slot, hh.size(),
              c.pos0);
      }
      m.set_tokens(c.pos0, c.n, t.data());
      std::vector<int32_t> pr(std::max(0, c.n_pred));  // copy drafts: the request's prediction
      if (c.n_pred > 0) bcast_payload(ring, pr.data(), pr.size() * 4, rank);
      set_prediction(m.slot(), pr.data(), (int)pr.size());
    } else if (c.op == kCmdImages) {
      if (c.n <= 0) {
        m.set_images(0, nullptr, nullptr, nullptr);
      } else {
        std::vector<int32_t> lh(2 * c.n);
        bcast_payload(ring, lh.data(), lh.size() * 4, rank);
        size_t rows = 0;
        for (int i = 0; i < c.n; ++i) rows += lh[c.n + i] - lh[i];
        std::vector<uint16_t> img(rows * 5120);
        bcast_payload(ring, img.data(), img.size() * 2, rank);
        m.set_images(c.n, lh.data(), lh.data() + c.n, img.data());
      }
    } else if (c.op == kCmdPrefill) {
      wd.started = now_s();
      const uint64_t n = run_prefill(m, c);
      if (n != ~0ull) m.wait(n);
      m.drain();
      wd.started = 0;
    } else if (c.op == kCmdRows) {
      wd.started = now_s();
      m.wait(run_rows(m, c));
      wd.started = 0;
    } else if (c.op != kCmdState) {
      die("rank %d: unknown command %d", rank, c.op);
    }
  }
  if (prof) CUDA_CHECK(cudaProfilerStop());
}

}  // namespace srv
