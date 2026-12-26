// Rank 0 as a server (serve.h, docs/protocol.md).
//
// Threads: the reader takes the front-end's frames (a new connection replaces the old one, whose
// requests then count as cancelled); the writer sends HELLO / TOKENS / DONE, so the engine never
// blocks on the socket; the engine (the caller's thread) runs the requests, every model call mirrored on
// the other ranks by a command (cmd.h).
//
// Scheduling (docs/batching.md, B1 and B2). A request's first run prefills its prompt into a session slot
// and sends its first token; then it decodes with the others, as many as there are slots, a row each
// per step (batch_loop), or alone through the speculative loop (with drafts). A request that comes while
// others decode pauses them (prefill first), if it can have a slot: a free one, one whose session no
// request uses, or, with time-slicing (--slice), the slot of the paused request whose turn comes last.
// While more requests decode than there are slots, they take turns of --slice tokens. One slot is B1:
// one request decodes at a time, and a new one pauses it.
//
// Sessions. Each slot's working state (window rings, compressor carries, compressed caches) belongs to
// one session, live there. Every other kept session lives in the store (state.cu): its compressed
// caches by pages, an end snapshot (the whole ring and the carries at its last position) and window
// snapshots (the ring's last 128 positions) at the end of its last prompt and every snap_every positions,
// thinned further back (keep_snap). A request continues from the longest common prefix p of the session's history and its prompt
// (at most n - 1: the last prompt position runs again for its logits), restarting at the largest
// position q <= p from which the state can be rebuilt exactly:
//   - live: the working ring still holds q - 127 .. q - 1 when q >= E - 128 (E: the history's end),
//     and a ratio-2 entry completing at an odd q finds q - 1's projection in the carry when q - 1 >= E - 16;
//   - the end snapshot: the same about its position;
//   - a window snapshot at s: q = s (s even) or s - 1 (no carry is kept with it, so q is even);
//   - otherwise q = 0.
// The compressed caches are per position and append-only: entries below q are kept as they are (in the
// working buffers, or loaded from the store's pages); entries from q on are rewritten as the prefill
// passes them, and no row reads an entry beyond its own position.
// The ring's entries are exact for positions [max(lo, w - 256), end) and the carries' for [max(clo,
// w - 16), end): lo is where the state's lineage begins (a restored snapshot's first position), w past
// the last position anything wrote (a queued step, rejected drafts, the draft module's block keys).
// The draft module's windows (DSpark) follow the ring: every snapshot and restart carries them.
//
// CED (ServeOptions::ced, docs/ced.md): a turn of at least 128 new positions (n - q >= 128) runs the
// encoder over them and replays the decoder over [n - 128, n) from fresh rings, so it needs only the
// encoder's state at q; a shorter one runs every layer (an exact continuation) and needs the decoder
// layers' rings too. Those are not valid everywhere: window snapshots taken inside a CED prefill hold
// the encoder's rings only (Session::enc_snaps), and the live rings are valid from dec_lo on (from the
// replay's first position after a CED turn; nowhere after a cancelled one). The draft module's windows
// are the decoder's: the replay seeds them, and the encoder's snapshots hold none.
//
// Kept sessions (docs/engine.md): a planned stop moves the sessions to the disk tier and every rank
// indexes its file (state.cu); this server writes their histories beside it (keep). The next start
// whose store reused those files reads them back in (load_kept), and the front-end's session ids find
// their sessions as before the stop.
#include "dspark/dspark.h"
#include "model/batch_cost.h"
#include "model/prefill_plan.h"
#include "server/serve.h"
#include "server/copy.h"
#include "server/weave.h"

#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <iterator>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <thread>
#include <vector>

#include <cuda_profiler_api.h>

#include "common/check.h"
#include "model/nvtx.h"
#include "common/frontend_protocol.h"
#include "common/keepfile.h"

namespace srv {
namespace {

// Image rows plus room for a 1M-token prompt and framing; matches frontend/src/protocol.rs.
constexpr uint32_t kMaxFrame = fe::kMaxImages * fe::kMaxImageRows * fe::kImageDim * 2u + (8u << 20);
constexpr int kIoCpu = 12;

std::atomic<bool> g_stop{false};
bool g_prof = false;  // rank 0 opened nsys's capture range (--profile-from-req)
void on_signal(int) { g_stop = true; }

bool read_all(int fd, void* p, size_t n) {
  auto* b = static_cast<char*>(p);
  while (n > 0) {
    const ssize_t r = read(fd, b, n);
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) return false;
    b += r;
    n -= size_t(r);
  }
  return true;
}

bool write_all(int fd, const void* p, size_t n) {
  auto* b = static_cast<const char*>(p);
  while (n > 0) {
    const ssize_t r = write(fd, b, n);
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) return false;
    b += r;
    n -= size_t(r);
  }
  return true;
}

uint64_t us(double s) { return s > 0 ? uint64_t(s * 1e6) : 0; }

double unix_now() { return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(); }

// One front-end connection. Once it is closed or replaced its requests count as cancelled and frames
// for it are dropped; the descriptor closes with the last reference.
struct Conn {
  const int fd;
  std::atomic<bool> dead{false};
  std::mutex mu;
  std::set<uint64_t> cancel;  // CANCELs received (ids are per connection)
  explicit Conn(int f) : fd(f) {}
  ~Conn() { close(fd); }
  void kill() {
    if (!dead.exchange(true)) shutdown(fd, SHUT_RDWR);
  }
};
using ConnP = std::shared_ptr<Conn>;

struct Request {
  ConnP conn;
  fe::SubmitHeader h{};
  std::vector<int32_t> stop, prompt;
  double t_recv = 0;
  // vision (fe::kFlagImages): the image spans and their rows, bf16 [sum rows][kImageDim]; empty for text
  std::vector<fe::ImageSpan> spans;
  std::vector<uint16_t> img;
  std::vector<int32_t> pred;  // copy drafts (fe::kFlagPrediction): the client's prediction as token ids
};

struct Event {
  bool release = false;
  uint64_t session = 0;  // release
  Request rq;            // submit
};

// A frame: header, fixed struct, then arrays.
struct Frame {
  std::vector<char> buf;
  explicit Frame(uint16_t type) : buf(sizeof(fe::FrameHeader)) {
    const fe::FrameHeader h{0, type, 0};
    std::memcpy(buf.data(), &h, sizeof h);
  }
  template <class T>
  Frame& add(const T* p, size_t n = 1) {
    const char* c = reinterpret_cast<const char*>(p);
    buf.insert(buf.end(), c, c + n * sizeof(T));
    return *this;
  }
  std::vector<char> take() {
    const uint32_t size = uint32_t(buf.size() - sizeof(fe::FrameHeader));
    std::memcpy(buf.data(), &size, sizeof size);
    return std::move(buf);
  }
};

class Io {
 public:
  Io(const std::string& path, std::vector<char> hello) : path_(path), hello_(std::move(hello)) {
    lfd_ = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    if (lfd_ < 0 || path.size() >= sizeof addr.sun_path) die("serve: cannot make the socket %s", path.c_str());
    std::memcpy(addr.sun_path, path.c_str(), path.size() + 1);
    unlink(path.c_str());
    const mode_t old = umask(0177);  // the socket is created 0600
    const int rc = bind(lfd_, reinterpret_cast<sockaddr*>(&addr), sizeof addr);
    umask(old);
    if (rc != 0 || listen(lfd_, 4) != 0) die("serve: cannot listen on %s: %s", path.c_str(), std::strerror(errno));
    chmod(path.c_str(), 0600);
    rd_ = std::thread([this] {
      pin_self(kIoCpu);
      reader();
    });
    wr_ = std::thread([this] {
      pin_self(kIoCpu);
      writer();
    });
  }
  ~Io() {
    stop_ = true;
    wcv_.notify_all();
    rd_.join();
    wr_.join();
    close(lfd_);
    unlink(path_.c_str());
  }
  bool pop(Event& e, int timeout_ms) {
    std::unique_lock<std::mutex> l(mu_);
    if (!cv_.wait_for(l, std::chrono::milliseconds(timeout_ms), [&] { return !ev_.empty(); })) return false;
    e = std::move(ev_.front());
    ev_.pop_front();
    return true;
  }
  // a SUBMIT waits to be taken (time-slicing pauses the decode in flight for it)
  bool submit_waiting() {
    std::lock_guard<std::mutex> l(mu_);
    for (const Event& e : ev_)
      if (!e.release && !e.rq.conn->dead) return true;
    return false;
  }
  void send(const ConnP& c, std::vector<char> f) {
    if (c->dead) return;
    {
      std::lock_guard<std::mutex> l(wmu_);
      out_.emplace_back(c, std::move(f));
    }
    wcv_.notify_one();
  }
  static bool cancelled(const Request& r) {
    if (r.conn->dead || g_stop) return true;  // a stopping server ends the request in flight
    std::lock_guard<std::mutex> l(r.conn->mu);
    return r.conn->cancel.count(r.h.req_id) > 0;
  }
  // the server's stop ends r, not its client or its front-end going away
  static bool stopping(const Request& r) {
    if (!g_stop || r.conn->dead) return false;
    std::lock_guard<std::mutex> l(r.conn->mu);
    return r.conn->cancel.count(r.h.req_id) == 0;
  }
  static void forget(const Request& r) {
    std::lock_guard<std::mutex> l(r.conn->mu);
    r.conn->cancel.erase(r.h.req_id);
  }

 private:
  void push(Event&& e) {
    {
      std::lock_guard<std::mutex> l(mu_);
      ev_.push_back(std::move(e));
    }
    cv_.notify_one();
  }

  // One frame from c: false when the connection is to be closed.
  bool frame(const ConnP& c) {
    fe::FrameHeader h;
    if (!read_all(c->fd, &h, sizeof h) || h.size > kMaxFrame) return false;
    std::vector<char> p(h.size);
    if (!p.empty() && !read_all(c->fd, p.data(), p.size())) return false;
    if (h.type == fe::kHello) {
      fe::HelloFe hi;
      if (p.size() < sizeof hi) return false;
      std::memcpy(&hi, p.data(), sizeof hi);
      if (hi.version != fe::kVersion) {
        std::fprintf(stderr, "serve: front-end speaks version %u, not %u\n", hi.version, fe::kVersion);
        return false;
      }
    } else if (h.type == fe::kSubmit) {
      Event e;
      Request& r = e.rq;
      if (p.size() < sizeof r.h) return false;
      std::memcpy(&r.h, p.data(), sizeof r.h);
      const size_t npred = (r.h.flags & fe::kFlagPrediction) ? r.h.reserved : 0;  // copy drafts: the prediction
      const size_t base = sizeof r.h + 4 * (size_t(r.h.n_stop_ids) + r.h.n_prompt + npred);
      if (!(r.h.flags & fe::kFlagImages) ? p.size() != base : p.size() < base + 4) return false;
      r.stop.resize(r.h.n_stop_ids);
      r.prompt.resize(r.h.n_prompt);
      const char* a = p.data() + sizeof r.h;
      if (!r.stop.empty()) std::memcpy(r.stop.data(), a, r.stop.size() * 4);
      if (!r.prompt.empty()) std::memcpy(r.prompt.data(), a + r.stop.size() * 4, r.prompt.size() * 4);
      if (npred) {
        r.pred.resize(std::min<size_t>(npred, 1u << 18));
        std::memcpy(r.pred.data(), a + (r.stop.size() + r.prompt.size()) * 4, r.pred.size() * 4);
        for (int32_t& t : r.pred)
          if (t < 0 || t >= model::kVocab) t = -1;  // never a draft
      }
      if (r.h.flags & fe::kFlagImages) {  // vision: n, the spans, their rows
        uint32_t ni = 0;
        std::memcpy(&ni, p.data() + base, 4);
        if (ni < 1 || ni > fe::kMaxImages || p.size() < base + 4 + ni * sizeof(fe::ImageSpan)) return false;
        r.spans.resize(ni);
        std::memcpy(r.spans.data(), p.data() + base + 4, ni * sizeof(fe::ImageSpan));
        size_t rows = 0;
        for (const auto& s : r.spans) {
          if (s.rows < 3 || s.rows > fe::kMaxImageRows) return false;
          rows += s.rows;
        }
        const size_t off = base + 4 + ni * sizeof(fe::ImageSpan);
        if (p.size() != off + rows * fe::kImageDim * 2) return false;
        r.img.resize(rows * fe::kImageDim);
        std::memcpy(r.img.data(), p.data() + off, r.img.size() * 2);
      }
      r.conn = c;
      r.t_recv = now_s();
      push(std::move(e));
    } else if (h.type == fe::kCancel) {
      fe::Cancel x;
      if (p.size() < sizeof x) return false;
      std::memcpy(&x, p.data(), sizeof x);
      std::lock_guard<std::mutex> l(c->mu);
      if (c->cancel.size() > 4096) c->cancel.clear();  // ids of requests long gone
      c->cancel.insert(x.req_id);
    } else if (h.type == fe::kRelease) {
      fe::Release x;
      if (p.size() < sizeof x) return false;
      std::memcpy(&x, p.data(), sizeof x);
      Event e;
      e.release = true;
      e.session = x.session_id;
      push(std::move(e));
    }  // other types are skipped
    return true;
  }

  void reader() {
    ConnP cur;
    while (!stop_) {
      pollfd fds[2] = {{lfd_, POLLIN, 0}, {cur ? cur->fd : -1, POLLIN, 0}};
      if (poll(fds, 2, 200) <= 0) continue;
      if (fds[0].revents & POLLIN) {
        const int fd = accept4(lfd_, nullptr, nullptr, SOCK_CLOEXEC);
        if (fd >= 0) {
          if (cur) cur->kill();  // the new front-end replaces the old one
          cur = std::make_shared<Conn>(fd);
          send(cur, hello_);
          std::printf("serve: front-end connected\n");
        }
        continue;
      }
      if (cur && fds[1].revents && !frame(cur)) {
        cur->kill();
        cur.reset();
        std::printf("serve: front-end disconnected\n");
      }
    }
    if (cur) cur->kill();
  }

  void writer() {
    for (;;) {
      std::pair<ConnP, std::vector<char>> f;
      {
        std::unique_lock<std::mutex> l(wmu_);
        wcv_.wait(l, [&] { return stop_ || !out_.empty(); });
        if (stop_) return;
        f = std::move(out_.front());
        out_.pop_front();
      }
      if (!f.first->dead && !write_all(f.first->fd, f.second.data(), f.second.size())) f.first->kill();
    }
  }

  std::string path_;
  std::vector<char> hello_;
  int lfd_ = -1;
  std::atomic<bool> stop_{false};
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<Event> ev_;
  std::mutex wmu_;
  std::condition_variable wcv_;
  std::deque<std::pair<ConnP, std::vector<char>>> out_;
  std::thread rd_, wr_;
};

struct Session {
  int h = 0;                   // the store's handle, the same on every rank
  int prompt_end = 0;          // current request boundary, including regular snapshot multiples
  int reserved_tokens = 0;     // prompt plus maximum output while in flight
  int slot = -1;               // the slot whose working state is this session's (-1: none, the store's only)
  std::vector<int32_t> hist;   // the tokens whose state the session holds: positions [0, size)
  uint64_t used = 0;           // LRU clock
  int pe_snap = -1;            // the snapshot at its last prompt's end (when not a multiple of snap_every)
  int lo = 0, clo = 0, w = 0;  // the live state's exact ranges (the comment at the top)
  int end_lo = 0, end_clo = 0, end_w = 0;  // the end snapshot's
  // CED: the decoder layers' rings hold valid positions from dec_lo on (kNever: none), the end
  // snapshot's from end_dec_lo on; window snapshots holding the encoder layers' rings only
  int dec_lo = 0, end_dec_lo = 0;
  std::vector<int> enc_snaps;
  double t_used = 0;  // unix time of its last request (kept sessions age out by it)
  // WARM (DSGB10_REUSE_EXACT): positions [0, pf) of the history hold what the prefill path computed (a cold
  // prefill's bits); from pf on they are the decode step's (generated tokens, a step of prompt rows)
  int pf = 0;

  void prefilled(int pos, int rows) {
    w = std::max(w, pos + rows);
    // Local ratio-2 compression gathers complete pairs, but skips the
    // per-row carry. An odd rewind into this chunk must replay its pair.
    // Mirror attention_p eligibility conservatively, even near KV capacity.
    if (model::prefill_mode().pairs(pos, rows))
      clo = std::max(clo, pos + rows);
  }
};

// WARM: DSGB10_REUSE_EXACT=L (default 0: as before).
//   1: a prompt's short remainder (at most --small-rows positions after the restart point) runs through the prefill
//      path, not as a decode step. The step and the prefill sum in different orders, so the step's rerun of a
//      prefilled position left a state that is not the cold prefill's: the same request again (its whole prompt
//      reused but the last position) gave a different greedy text at close calls. With 1 it gives the cold text.
//   2: also, a request restarts only where every earlier position came from the prefill path (never inside or after
//      generated tokens, which the decode step computed), and where the turn runs as a cold prefill would (CED: at
//      least 128 positions before the prompt's end, when the prompt has 128). Then every reply is the cold reply of
//      its prompt, whatever the engine holds; a follow-up turn prefills the previous answer again.
// A time-sliced request's resume keeps the step (it reruns a position the step computed).
int reuse_exact() {
  static const int v = [] {
    const char* e = getenv("DSGB10_REUSE_EXACT");
    const int x = e ? atoi(e) : 0;
    if (x) std::printf("serve: DSGB10_REUSE_EXACT=%d\n", x);
    return x;
  }();
  return v;
}

// DSGB10_END_EARLY=1 (default 0: as before). A request that ends while others of its run go on (its stop id, its
// max_new_tokens, or its cancel seen) gets its DONE at that token, not when the run returns: its client's stream closes
// at once. Its session stays in flight until the run returns (finish() does the rest, unchanged), and from then on the
// next request that arrives pauses the run as an arrival does when a slot is free: the run returns, the ended requests'
// sessions are kept and their slots can be taken. No step's rows or arithmetic change; without an arrival nothing but
// the time of the DONE does.
bool end_early() {
  static const bool v = [] {
    const char* e = getenv("DSGB10_END_EARLY");
    const bool x = e && atoi(e) > 0;
    if (x) std::printf("serve: DSGB10_END_EARLY=1: a request's DONE goes out at the step where it ends\n");
    return x;
  }();
  return v;
}

// The server's index of a planned stop's kept sessions (keep(); keepfile.h: 0600 in a 0700 directory,
// whole or not at all): a header, then each session: id, handle, restart ranges, LRU clock and time,
// history, encoder-only snapshots.
constexpr char kSrvMagic[8] = {'D', 'S', 'G', 'B', '1', '0', 'S', '1'};
struct SrvHeader {
  char magic[8];
  uint64_t gen;  // the store's (state.cu): both indexes come from the same stop
  int64_t written;
  int32_t n_sess, next_h;
  uint64_t clock;
  uint64_t body_bytes, body_hash;
};

constexpr int kReplay = 128;          // CED's decoder replay
constexpr int kNever = 1 << 30;       // Session::dec_lo of rings that are valid nowhere

// The window snapshots a session keeps, by their distance d from its history's end E: every one (each
// `every` positions) while d < 8 * every; further back those at multiples of every * 2^k, k = 1, 2, ...
// as d passes 8, 16, 32, ... times every. That is four per doubling of d: a restart d positions before
// the end re-prefills at most d / 3 positions from the snapshot below it (at most a third of what the
// client dropped), and a session holds O(log E) snapshots (28 at 250k positions, not 245). As E grows
// the multiples coarsen, so a snapshot dropped once is never wanted again.
bool keep_snap(int s, int E, int every) {
  const int64_t d = (int64_t)E - s, dense = 8ll * every;
  if (d < dense) return true;
  int64_t g = 2ll * every;
  for (int64_t lim = 2 * dense; d >= lim; lim *= 2) g *= 2;
  return s % g == 0;
}

enum { kCold, kLive, kEnd, kSnap };
const char* const kHow[] = {"cold", "live", "end", "snapshot"};
struct Plan {
  int q = 0, how = kCold, snap = -1;
};

int lcp(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
  const size_t n = std::min(a.size(), b.size());
  size_t i = 0;
  while (i < n && a[i] == b[i]) ++i;
  return (int)i;
}

// A run's time split for the log: host ms from its start to the prompt's tokens and state operations
// issued (and their GPU time), the chunks' GPU time (Model::prefill_split; rows: steps of run_rows), host
// ms from the first token to the decode command, and from it to the first sample.
struct Turn {
  double ops_ms = 0, ops_gpu_ms = 0, rows_ms = 0, tail_ms = 0, dec1_ms = -1;
  float pf[4] = {};
  int chunks = 0;
  bool pending = false;  // the last chunk's split, read once the first token is out
  void add_split(const model::Model& m) {
    float f[4];
    m.prefill_split(f);
    for (int i = 0; i < 4; ++i) pf[i] += f[i];
  }
};

// A request from its start to its DONE. Between its runs (decode with the others, or alone) it waits in
// the turns; its next token to feed is out.back(), at position prompt + out - 1 (fed again if its KV is
// there already: the same values). A request whose session lost its slot resumes from the store: the
// prompt and the tokens sent so far, one row.
struct Flight {
  Request rq;
  model::Sampling sp;        // the seed fixed at the start: each run samples what one run would
  std::vector<int32_t> out;  // the tokens sent
  int q = 0;                 // the first run's restart point (DONE's cached tokens), its plan and split
  Plan pl;
  Turn tu;
  double t_start = 0, t_first = 0, t_paused = 0;
  double last_token_enqueue_s = 0.0;  // wall-clock timestamp of last token frame enqueued to frontend
  double paused_s = 0, resume_s = 0, dec_s = 0;  // waiting in turn, resuming (to each first token), decoding
  int slices = 0, decoded = 0, batched = 0;  // runs; tokens decoded, of them in batches
  DecodeEnd de;                      // the slices' drafts, summed
  double spec_tok = 1, spec_ms = 0;  // the drafts' rate (SpecRate) from slice to slice
  double t_done = 0;                 // DSGB10_END_EARLY: when its DONE went out inside its run (0: not yet), and its reason
  uint32_t why_done = 0;
  int turn = 0;  // tokens of its turn decoded so far, when the interleave cut the turn into several runs
  // Saved speculative continuation from the previous paused run (cleared on slot change/restore).
  int next_slot = -1, next_rows = 0, next_pos0 = 0;
  int32_t next_tok[model::ops::kSessTok] = {};
  void clear_cont() { next_slot = -1, next_rows = 0, next_pos0 = 0; }
};

int valid_cont(const Flight& f, int slot, int pos, int pos_end) {
  if (f.next_rows <= 1 || f.next_slot != slot || f.next_pos0 != pos) return 0;
  if (f.out.empty() || f.next_tok[0] != f.out.back()) return 0;
  const int max_r = std::min({f.next_rows, (int)model::ops::kSessTok, pos_end - pos});
  return max_r > 1 ? max_r : 0;
}

// A prompt read in progress (docs/batching.md, the prefill interleave): a flight's first run, or the resume
// of one whose session lost its slot, from its plan to its first token (Server::begin, chunk, end). Between
// its chunks its session is in flight and live in its slot with the history read so far, which is the state
// a cancelled read leaves: other requests' commands run in their own slots meanwhile, and a fork of it
// starts from what it has read.
struct Read : weave::Entry {
  Flight f;
  bool resume = false;
  std::vector<int32_t> cont;  // a resume's prompt: the request's, then the tokens sent so far
  Turn resumed;               // a resume's split (the log splits a request's first run)
  double t0 = 0;              // its start
  int q = 0;                  // the restart point: it reads [q, n)
  bool owns_images = false;   // this read installed image rows on the ranks
  int slot = -1;
  bool all_pf = true;
  int src_pf = 0;             // WARM: the source's prefill frontier
  model::SampleOut first{};   // the last chunk's sample
  int first_row = 0;
  float ops_gpu_ms = 0;       // its state operations' GPU time, read when another read took the marks
  double t_chunk = 0, idle_s = 0;  // when its last chunk ended; the time between its chunks, summed
  bool replay_pending = false;     // CED encoder finished at n; awaiting separate replay-only phase
  bool replay_done = false;        // sampling phase completed (distinguishes cancel-before-replay from done)
  bool end_snap = false;           // endpoint snapshot at n was requested in encoder phase
  const std::vector<int32_t>& prompt() const { return resume ? cont : f.rq.prompt; }
  Turn& tu() { return resume ? resumed : f.tu; }
};

// b's drafts and steps added to a's (a request's decode slices)
void add(DecodeEnd& a, const DecodeEnd& b) {
  a.vsteps += b.vsteps, a.verified += b.verified, a.accepted += b.accepted;
  for (int r = 0; r <= model::ops::kDrafts; ++r) a.rows_hist[r] += b.rows_hist[r];
  for (int r = 0; r <= model::kMaxRows; ++r) a.gpu_ms[r] += b.gpu_ms[r], a.gpu_n[r] += b.gpu_n[r];
  if (b.gate_n) {
    a.gate_min = a.gate_n ? std::min(a.gate_min, b.gate_min) : b.gate_min;
    a.gate_max = a.gate_n ? std::max(a.gate_max, b.gate_max) : b.gate_max;
    a.gate_sum += b.gate_sum, a.gate_n += b.gate_n;
  }
}

class Server {
 public:
  Server(model::Model& m, comm::Ring& ring, Watchdog& wd, const ServeOptions& o, Io& io, size_t budget)
      : m_(m), ring_(ring), wd_(wd), o_(o), io_(io), budget_(budget), slot_(m.slots(), 0) {}

  // Requests let go after their session's last one ended first, then those that waited for a slot (when
  // one is there), then the front-end's frames, then the work in flight: with prompt reads in progress a
  // chunk of one and a run of the requests decoding in turn (weave), else a run (run).
  void loop() {
    while (!g_stop) {
      sweep();
      Event e;
      const bool should_yield = std::exchange(yield_decode_, false);
      bool suppress_run = false;
      if (owner_.active || pending_replay_serial_ != 0) {
        weave();
        continue;
      }
      if (should_yield && !rot_.empty()) {
        grace_until_ = o_.weave_ms > 0 ? now_s() + 1e-3 * std::min(o_.weave_ms, 100) : 0;
        run();
        grace_until_ = 0;
        continue;
      }
      if (pf_due_first_on() && pf_deadline_on() && deadline_.pending && ws_.decode_due && !rot_.empty()) {
        if (run()) continue;
        ws_.ran();  // clear due so we fall through and service events/releases or blocked reads
        suppress_run = true;
      }
      if (!ready_.empty()) {
        Request rq = std::move(ready_.front());
        ready_.pop_front();
        admit(std::move(rq));
      } else if (!wait_.empty() && can_admit(wait_.front())) {
        Request rq = std::move(wait_.front());
        wait_.pop_front();
        admit(std::move(rq));
      } else if (io_.pop(e, rot_.empty() && reads_.empty() ? 250 : 0)) {
        if (e.release) {
          if (flying_.count(e.session)) later_.insert(e.session);
          else release(e.session);
        } else if (!e.rq.conn->dead) {  // a gone front-end's requests need no answer
          // New arrivals must not overtake a long request waiting for space.
          if (m_.kv_blocks() && !wait_.empty()) wait_.push_back(std::move(e.rq));
          else admit(std::move(e.rq));
        }
      } else if (!reads_.empty()) {
        weave();
      } else if (!suppress_run && !rot_.empty() && !run()) {
        // nothing was admissible: wait a moment instead of spinning on the same state. Only an event
        // can change it, and io_.pop above (non-blocking while the rotation holds requests) brings it.
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
      }
    }
    // the stop ends what is paused or held with an error (Io::stopping): "the server is stopping"
    drain_owner_for_stop();
    sweep();
    for (std::deque<Request>* d : {&ready_, &held_, &wait_}) {
      for (const Request& rq : *d) done(rq, fe::kCancelled, 0, 0, now_s(), 0), Io::forget(rq);
      d->clear();
    }
    if (owner_.active) die("serve: keep() reached with active prefill slice owner");
    keep();
    bcast(ring_, Cmd{});  // stop the other ranks
  }

  // The sessions an earlier run kept at its planned stop (keep), when the store reused that stop's
  // files (Model::state_kept: the same generation): their histories and ranges from o_.keep_index, which
  // goes once read, so that a crash from now on starts clean. Sessions it names that the store does not
  // hold on disk, or unused for keep_age_s, are dropped, and so are the store's sessions it does not name.
  void load_kept() {
    if (o_.keep_index.empty()) return;
    const double t0 = now_s();
    std::vector<uint8_t> f;
    std::string why;
    const bool got = keepfile::read_private(o_.keep_index, 16ull << 30, &f, &why);
    unlink(o_.keep_index.c_str());
    unlink((o_.keep_index + ".new").c_str());
    const uint64_t gen = m_.state_kept();
    std::map<uint64_t, Session> kept;
    SrvHeader hd{};
    if (got && f.size() >= sizeof hd) std::memcpy(&hd, f.data(), sizeof hd);
    if (!got) {
      // why: "" when there is none
    } else if (!gen) {
      why = "the store did not reuse its files";
    } else if (f.size() < sizeof hd || std::memcmp(hd.magic, kSrvMagic, sizeof kSrvMagic) != 0 || hd.gen != gen ||
               hd.body_bytes != f.size() - sizeof hd ||
               keepfile::fnv(f.data() + sizeof hd, hd.body_bytes) != hd.body_hash || hd.n_sess < 0) {
      why = "the index is not of the stop whose files the store reused";
    } else {
      keepfile::Reader r{f.data() + sizeof hd, (size_t)hd.body_bytes};
      const double wall = unix_now();
      for (int i = 0; i < hd.n_sess && r.ok; ++i) {
        const uint64_t id = r.get<uint64_t>();
        Session s;
        s.h = r.get<int32_t>(), s.pe_snap = r.get<int32_t>();
        s.end_lo = r.get<int32_t>(), s.end_clo = r.get<int32_t>(), s.end_w = r.get<int32_t>(), s.end_dec_lo = r.get<int32_t>();
        s.pf = r.get<int32_t>();
        s.used = r.get<uint64_t>();
        s.t_used = r.get<double>();
        const int nh = r.get<int32_t>(), ne = r.get<int32_t>();
        if (!r.ok || nh < 0 || nh > o_.max_ctx || ne < 0 || ne > 4096) {
          r.ok = false;
          break;
        }
        s.hist.resize(nh);
        for (int32_t& t : s.hist) t = r.get<int32_t>();
        s.enc_snaps.resize(ne);
        for (int& e : s.enc_snaps) e = r.get<int32_t>();
        bool ok = r.ok && id && !kept.count(id) && s.h > 0 && wall - s.t_used <= o_.keep_age_s;
        for (const int32_t t : s.hist) ok = ok && t >= 0 && t < model::kVocab;
        const model::Model::StateInfo si = m_.state_info(s.h);
        ok = ok && si.on_disk && si.saved <= nh && si.end_pos <= nh;
        for (const auto& [k, x] : kept) ok = ok && x.h != s.h;
        s.lo = s.clo = s.w = s.dec_lo = 0;  // nothing is live
        if (ok) kept.emplace(id, std::move(s));
      }
      if (!r.ok || r.at != r.n) {
        kept.clear();
        why = "the index is damaged";
      }
    }
    // the store's sessions that no kept session names go
    std::vector<StateOp> v;
    std::set<int> named;
    for (const auto& [id, s] : kept) named.insert(s.h);
    int top = 0;
    for (const int h : m_.state_sessions()) {
      top = std::max(top, h);
      if (!named.count(h)) v.push_back({kStFree, h, 0, 0});
    }
    if (!v.empty()) state(v);
    next_h_ = std::max({next_h_, top + 1, kept.empty() ? 0 : hd.next_h});
    for (auto& [id, s] : kept) clock_ = std::max(clock_, s.used);
    size_t positions = 0;
    for (const auto& [id, s] : kept) positions += s.hist.size();
    if (!kept.empty()) clock_ = std::max<uint64_t>(clock_, hd.clock);
    sess_.insert(std::make_move_iterator(kept.begin()), std::make_move_iterator(kept.end()));
    if (!why.empty() || !sess_.empty() || !v.empty())
      std::printf("serve: kept sessions: %zu back (%zu positions, %.2f GiB on disk), %zu of the store's dropped, in %.1f ms%s%s\n",
                  sess_.size(), positions, m_.state_disk_bytes() / 1073741824.0, v.size(), 1e3 * (now_s() - t0),
                  why.empty() ? "" : "; ", why.c_str());
  }

 private:
  // Every rank: c's state operations, then c (rank 0's part of c.op is the caller's). c carries the
  // sessions live in the slots, which the store keeps (pinned).
  void issue(Cmd& c) {
    WatchdogGuard wg(wd_);
    for (size_t s = 0; s < slot_.size(); ++s) {
      const auto it = slot_[s] ? sess_.find(slot_[s]) : sess_.end();
      c.live[s] = it == sess_.end() ? 0 : it->second.h;
    }
    bcast(ring_, c);
    apply_ops(m_, c);
  }
  // State operations on every rank, in commands of kMaxOps.
  void state(const std::vector<StateOp>& v) {
    for (size_t i = 0; i < v.size(); i += kMaxOps) {
      Cmd c{};
      c.op = kCmdState;
      c.n_ops = (int)std::min<size_t>(kMaxOps, v.size() - i);
      std::copy(v.begin() + i, v.begin() + i + c.n_ops, c.ops);
      issue(c);
    }
  }
  // A planned stop (SIGTERM): the sessions kept for the next start (load_kept; docs/engine.md). The slots'
  // sessions' states go to the store; sessions unused for keep_age_s are freed; those in device memory
  // are spilled to the disk tier, the most recently used first, as far as keep_bytes goes (the rest
  // freed); then every rank syncs its file and writes its index (kStKeep), and this server the kept
  // sessions' histories with the same generation. Spilling may drop the file's least recently used
  // sessions to make room (forget_evicted).
  void keep() {
    if (!o_.keep_bytes || o_.keep_index.empty()) return;
    const double t0 = now_s(), wall = unix_now();
    for (int s = 0; s < (int)slot_.size(); ++s) persist_slot(s, true);
    std::vector<StateOp> v;
    std::vector<std::pair<uint64_t, uint64_t>> ram;  // (used, id): the sessions in device memory
    int old = 0, before = 0;
    for (auto it = sess_.begin(); it != sess_.end();) {
      if (wall - it->second.t_used > o_.keep_age_s) {
        v.push_back({kStFree, it->second.h, 0, 0});
        it = sess_.erase(it);
        ++old;
        continue;
      }
      if (m_.state_info(it->second.h).on_disk) ++before;
      else ram.emplace_back(it->second.used, it->first);
      ++it;
    }
    std::sort(ram.rbegin(), ram.rend());
    size_t bytes = 0;
    int spilled = 0, freed = 0;
    for (const auto& [used, id] : ram) {
      const Session& s = sess_.at(id);
      const size_t b = m_.state_info(s.h).bytes;
      if (bytes + b <= o_.keep_bytes) {
        v.push_back({kStSpill, s.h, 0, 0});
        bytes += b, ++spilled;
      } else {
        v.push_back({kStFree, s.h, 0, 0});
        sess_.erase(id);
        ++freed;
      }
    }
    state(v);
    forget_evicted();  // dropped from the file to make room
    uint64_t gen = rng_();
    gen += !gen;
    state({{kStKeep, -1, (int32_t)(uint32_t)gen, (int32_t)(uint32_t)(gen >> 32)}});
    const double t1 = now_s();
    std::vector<uint8_t> f(sizeof(SrvHeader));
    using keepfile::put;
    int n = 0;
    for (const auto& [id, s] : sess_) {
      if (!m_.state_info(s.h).on_disk) continue;
      ++n;
      put<uint64_t>(f, id), put<int32_t>(f, s.h), put<int32_t>(f, s.pe_snap);
      put<int32_t>(f, s.end_lo), put<int32_t>(f, s.end_clo), put<int32_t>(f, s.end_w), put<int32_t>(f, s.end_dec_lo);
      put<int32_t>(f, s.pf);
      put<uint64_t>(f, s.used), put<double>(f, s.t_used);
      put<int32_t>(f, (int32_t)s.hist.size()), put<int32_t>(f, (int32_t)s.enc_snaps.size());
      for (const int32_t t : s.hist) put<int32_t>(f, t);
      for (const int e : s.enc_snaps) put<int32_t>(f, e);
    }
    SrvHeader hd{};
    std::memcpy(hd.magic, kSrvMagic, sizeof kSrvMagic);
    hd.gen = gen, hd.written = (int64_t)unix_now(), hd.n_sess = n, hd.next_h = next_h_, hd.clock = clock_;
    hd.body_bytes = f.size() - sizeof hd;
    hd.body_hash = keepfile::fnv(f.data() + sizeof hd, hd.body_bytes);
    std::memcpy(f.data(), &hd, sizeof hd);
    std::string why;
    const bool ok = keepfile::write_atomic(o_.keep_index, f.data(), f.size(), &why);
    std::printf("serve: kept sessions: %d for the next start (%d on disk before, %d spilled now: %.2f GiB; %d freed past "
                "%.1f GiB, %d unused for %.0f days), the ranks' files synced and indexed in %.2f s; histories %.1f KiB "
                "in %.1f ms%s%s\n",
                ok ? n : 0, before, spilled, bytes / 1073741824.0, freed, o_.keep_bytes / 1073741824.0, old,
                o_.keep_age_s / 86400, t1 - t0, f.size() / 1024.0, 1e3 * (now_s() - t1), ok ? "" : ": NOT WRITTEN, ",
                why.c_str());
  }

  // Operations that move session x's working state (its slot's) into the store: its compressed caches as
  // far as its history goes, and its end snapshot. They act on its slot (the command's).
  void persist_ops(Session& x, std::vector<StateOp>& v) {
    const int E = (int)x.hist.size();
    const model::Model::StateInfo info = m_.state_info(x.h);
    if (info.saved < E) v.push_back({kStSave, x.h, info.saved, E});
    if (info.end_pos != E) {
      v.push_back({kStSnapEnd, x.h, E, 0});
      x.end_lo = x.lo, x.end_clo = x.clo, x.end_w = x.w, x.end_dec_lo = x.dec_lo;
    }
  }
  // Slot s's session's state into the store, in a command of its own acting on s; `free`: the slot is let
  // go (its session then lives in the store only).
  void persist_slot(int s, bool free) {
    Session* x = slot_[s] ? find(slot_[s]) : nullptr;
    if (free) {
      slot_[s] = 0;
      if (x) x->slot = -1;
    }
    if (!x) return;
    std::vector<StateOp> v;
    persist_ops(*x, v);
    if (v.empty()) return;
    Cmd c{};
    c.op = kCmdState;
    c.slot = s;
    c.n_ops = (int)v.size();
    std::copy(v.begin(), v.end(), c.ops);
    issue(c);
  }
  void release(uint64_t id) {
    const auto it = sess_.find(id);
    if (it == sess_.end()) return;
    state({{kStFree, it->second.h, 0, 0}});
    if (it->second.slot >= 0) slot_[it->second.slot] = 0;
    sess_.erase(it);
  }
  // Session s's window snapshots that keep_snap no longer keeps at its history's end, dropped (not the
  // one at its last prompt's end).
  void thin(Session& s) {
    if (!o_.snap_thin) return;
    const int E = (int)s.hist.size();
    auto gone = [&](int sn) { return sn != s.pe_snap && !keep_snap(sn, E, o_.snap_every); };
    std::vector<StateOp> v;
    for (const int sn : m_.state_info(s.h).snaps)
      if (gone(sn)) v.push_back({kStDropSnap, s.h, sn, 0});
    s.enc_snaps.erase(std::remove_if(s.enc_snaps.begin(), s.enc_snaps.end(), gone), s.enc_snaps.end());
    if (!v.empty()) state(v);
  }
  // Sessions the store evicted to make room (an operation found its pool full) are gone here too.
  void forget_evicted() {
    for (const int h : m_.state_evicted())
      for (auto it = sess_.begin(); it != sess_.end(); ++it)
        if (it->second.h == h) {
          std::printf("serve: session %016llx evicted to make room\n", (unsigned long long)it->first);
          if (it->second.slot >= 0) slot_[it->second.slot] = 0;
          sess_.erase(it);
          break;
        }
  }
  // Least recently used sessions out until the store fits the budget: spilled to the disk tier (one live
  // in a slot saved first, and the slot let go), or freed without one. Sessions in flight stay.
  void evict(uint64_t keep) {
    const bool disk = m_.state_disk_capacity() > 0;
    std::vector<StateOp> v;
    std::vector<uint64_t> out;
    size_t bytes = m_.state_bytes();
    while (bytes > budget_) {
      auto victim = sess_.end();
      for (auto it = sess_.begin(); it != sess_.end(); ++it)
        if (it->first != keep && !flying_.count(it->first) && std::find(out.begin(), out.end(), it->first) == out.end() &&
            (victim == sess_.end() || it->second.used < victim->second.used) &&
            !(disk && m_.state_info(it->second.h).on_disk))
          victim = it;
      if (victim == sess_.end()) break;
      const auto& x = victim->second;
      const size_t b = m_.state_info(x.h).bytes;
      if (m_.kv_blocks() && x.slot >= 0) {
        // The snapshot budget is independent of the live KV pool. Reclaim
        // redundant pages without evicting a complete, directly usable run.
        if (b) {
          state({{kStTrimLive, x.h, x.prompt_end, kReplay}});
          bytes -= std::min(bytes, b - m_.state_info(x.h).bytes);
        }
        out.push_back(victim->first);
        continue;
      }
      std::printf("serve: %s session %016llx (%.1f MiB, %zu positions)\n", disk ? "spill" : "evict",
                  (unsigned long long)victim->first, b / 1048576.0, victim->second.hist.size());
      bytes -= std::min(bytes, b);
      if (disk) {
        if (victim->second.slot >= 0) persist_slot(victim->second.slot, true);  // what it holds live goes with it
        v.push_back({kStSpill, victim->second.h, 0, 0});
        out.push_back(victim->first);
        continue;
      }
      v.push_back({kStFree, victim->second.h, 0, 0});
      if (victim->second.slot >= 0) slot_[victim->second.slot] = 0;
      sess_.erase(victim);
    }
    if (!v.empty()) state(v);
    forget_evicted();  // dropped from the disk tier to make room
  }
  // A request's session (or a fork's base) that was spilled comes back to the store before its plan
  // sees it. The slots' sessions stay where they are (every command pins them).
  void unspill(const fe::SubmitHeader& h, const std::vector<int32_t>& prompt) {
    Session* x = find(h.session_id);
    uint64_t id = h.session_id;
    if (!x && h.base_session_id) x = find(h.base_session_id), id = h.base_session_id;
    if (!x) return;
    const model::Model::StateInfo si = m_.state_info(x->h);
    if (!si.on_disk) return;
    // Disk metadata gives an upper bound. Re-plan after a possibly partial restore.
    const int n = (int)prompt.size();
    if (choose(*x, false, std::min(lcp(x->hist, prompt), n - 1), n).q == 0) return;
    const double t0 = now_s();
    state({{kStUnspill, x->h, 0, 0}});
    m_.drain();
    std::printf("serve: session %016llx back from disk: %.1f MiB, %zu positions, in %.1f ms\n", (unsigned long long)id,
                si.disk_bytes / 1048576.0, x->hist.size(), 1e3 * (now_s() - t0));
    forget_evicted();
  }

  // The earliest position a restart of s could start from (its snapshots, its end), for the log; -1:
  // none
  int first_restart(const Session& s) const {
    const model::Model::StateInfo info = m_.state_info(s.h);
    int r = info.end_pos;
    for (const int sn : info.snaps) {
      const int q = sn & 1 ? sn - 1 : sn;
      if (r < 0 || q < r) r = q;
    }
    return r;
  }

  // The restart point for continuing session s (its state live or stored) after a common prefix of p,
  // for a prompt of n positions.
  Plan choose(const Session& s, bool live, int p, int n) const {
    Plan best;
    const model::Model::StateInfo info = m_.state_info(s.h);
    p = live ? p : std::min(p, info.saved);  // a stored session's compressed caches go as far as its pages
    const int lvl = reuse_exact();
    if (lvl >= 2) p = std::min(p, s.pf);  // WARM: never from positions the decode step computed
    auto consider = [&](int q, int how, int snap) {
      if (q > best.q) best = Plan{q, how, snap};
    };
    // CED: a restart at q leaving fewer than 128 positions needs the decoder's rings valid at q
    // (WARM level 2: and a prompt of 128 or more always runs CED, as its cold prefill does)
    auto usable = [&](int q, bool dec_ok) {
      if (!o_.ced) return true;
      if (lvl >= 2) return n - q >= kReplay || (dec_ok && n < kReplay);
      return n - q >= kReplay || dec_ok;
    };
    // with the ring and the carries as they were at position `end` (exact for [max(lo, w - 256), end)
    // and [max(clo, w - 16), end)), at most at `cap`
    auto from_ring = [](int end, int cap, int lo, int clo, int w) {
      int q = std::min(cap, end);
      if ((q & 1) && q - 1 < std::max(clo, w - 16)) --q;
      return q >= 0 && std::max(0, q - 128) >= std::max(lo, w - 256) ? q : -1;
    };
    // CED: else the latest restart that replays the decoder
    auto ring = [&](int end, int lo, int clo, int w, int dec_lo) {
      const int q = from_ring(end, p, lo, clo, w);
      return q < 0 || usable(q, std::max(0, q - 127) >= dec_lo) ? q
                                                                 : from_ring(end, std::min(p, n - kReplay), lo, clo, w);
    };
    if (live) consider(ring((int)s.hist.size(), s.lo, s.clo, s.w, s.dec_lo), kLive, -1);
    if (info.end_pos >= 0) consider(ring(info.end_pos, s.end_lo, s.end_clo, s.end_w, s.end_dec_lo), kEnd, -1);
    for (const int sn : info.snaps) {
      const int q = sn & 1 ? sn - 1 : sn;
      if (q <= p && usable(q, std::find(s.enc_snaps.begin(), s.enc_snaps.end(), sn) == s.enc_snaps.end()))
        consider(q, kSnap, sn);
    }
    return best;
  }

  void tokens_burst(const Request& rq, const int32_t* ids, int count) {
    if (count <= 0) return;
    const fe::TokensHeader t{rq.h.req_id, (uint32_t)count, 0u};
    Frame f(fe::kTokens);
    f.add(&t);
    for (int j = 0; j < count; ++j) {
      const uint32_t id = (uint32_t)ids[j];
      f.add(&id);
    }
    io_.send(rq.conn, f.take());
  }

  static bool tokens_burst_on() {
    static const bool on = !getenv("DSGB10_TOKENS_BURST") || atoi(getenv("DSGB10_TOKENS_BURST")) != 0;
    return on;
  }

  void tokens(const Request& rq, const model::SampleOut& o, int row) {
    if (o.row[row].flags & model::ops::kSampBad) {
      std::fprintf(stderr, "ERROR: refused to emit uncertified/numerical token for req=%llu (flags=0x%x)\n",
                   (unsigned long long)rq.h.req_id, o.row[row].flags);
      return;
    }
    const bool lp = rq.h.flags & fe::kFlagLogprobs;
    const int nt = lp ? std::min<int>({(int)rq.h.n_top_logprobs, model::ops::kTopLogprobs, o.n_top}) : 0;
    const fe::TokensHeader t{rq.h.req_id, 1, (lp ? fe::kTokLogprobs : 0u) | (nt ? fe::kTokTop : 0u)};
    const uint32_t id = (uint32_t)o.row[row].token;
    Frame f(fe::kTokens);
    f.add(&t).add(&id);
    if (lp) f.add(&o.row[row].logprob);
    for (int k = 0; k < nt; ++k) {
      const fe::TopLogprob x{(uint32_t)o.top_id[row][k], o.top_lp[row][k]};
      f.add(&x);
    }
    io_.send(rq.conn, f.take());
  }

  void done(const Request& rq, uint32_t reason, uint32_t cached, uint32_t sent, double t_start, double t_first,
            std::string err = "") {
    // cut short by the server's stop, an answer is an error to its client, not a finished one
    if (reason == fe::kCancelled && Io::stopping(rq)) reason = fe::kError, err = "the server is stopping";
    const double t_end = now_s();
    if (t_first <= 0) t_first = t_end;
    fe::DoneHeader d{};
    d.req_id = rq.h.req_id;
    d.reason = reason;
    d.prompt_tokens = rq.h.n_prompt;
    d.cached_tokens = cached;
    d.completion_tokens = sent;
    d.queue_us = us(t_start - rq.t_recv);
    d.prefill_us = us(t_first - t_start);
    d.decode_us = us(t_end - t_first);
    d.error_len = (uint32_t)err.size();
    io_.send(rq.conn, Frame(fe::kDone).add(&d).add(err.data(), err.size()).take());
    if (!err.empty()) std::printf("serve: request %llu: %s\n", (unsigned long long)rq.h.req_id, err.c_str());
  }

  // A submit: held while its session is in flight (a session's requests run one at a time); waiting while
  // no slot can be had (every slot's session in flight, and no time-slicing); else started.
  void admit(Request&& rq) {
    if (flying_.count(rq.h.session_id)) return held_.push_back(std::move(rq));
    const auto it = sess_.find(rq.h.session_id);
    const int need = need_clamped(rq);
    if ((it == sess_.end() || it->second.slot < 0 || !fits(it->second.slot, need)) && !can_admit(rq))
      return wait_.push_back(std::move(rq));
    start(std::move(rq));
  }

  // A request checked, then its flight's first run.
  void start(Request&& rq) {
    Flight f;
    f.rq = std::move(rq);
    const fe::SubmitHeader& h = f.rq.h;
    f.t_start = now_s();
    const int n = (int)f.rq.prompt.size();
    std::string err;
    if (n < 1) err = "empty prompt";
    else if (n >= o_.max_ctx) err = "a prompt of " + std::to_string(n) + " tokens does not fit the context of " + std::to_string(o_.max_ctx);
    else if (h.session_id == 0) err = "session id 0";
    else if (h.max_new_tokens < 1) err = "max_new_tokens 0";
    else if (f.rq.stop.size() > (size_t)kMaxStop) err = "more than " + std::to_string(kMaxStop) + " stop ids";
    else if (!(h.temperature >= 0.f) || !(h.top_p > 0.f && h.top_p <= 1.f)) err = "bad sampling parameters";
    for (const int32_t t : f.rq.prompt)
      if (err.empty() && (t < 0 || t >= model::kVocab)) err = "token id out of range";
    for (size_t i = 0, end = 0; err.empty() && i < f.rq.spans.size(); ++i) {  // vision: spans in order, all image ids
      const fe::ImageSpan& s = f.rq.spans[i];
      if (s.rows < 3 || s.start < end || (size_t)s.start + s.rows >= (size_t)n) err = "bad image span";
      for (uint32_t k = 0; err.empty() && k < s.rows; ++k)
        if ((uint32_t)f.rq.prompt[s.start + k] != fe::kImageTokenId) err = "image span over a text token";
      end = (size_t)s.start + s.rows;
    }
    if (!err.empty() || Io::cancelled(f.rq)) {
      done(f.rq, err.empty() ? fe::kCancelled : fe::kError, 0, 0, f.t_start, 0, err);
      return Io::forget(f.rq);
    }
    f.sp.temperature = h.temperature;
    f.sp.top_p = h.top_p;
    // couple (DSGB10_GSAMPLE): the Gumbel-path bit rides in top_k (model.h); without the variable this is the old value
    // (a top-k of 2^30 or more keeps every token either way)
    f.sp.top_k = model::gsample_top_k((int32_t)std::min<uint32_t>(h.top_k, (1u << 30) - 1), h.temperature, h.top_p,
                                      (h.flags & fe::kFlagSeed) != 0);
    f.sp.n_top = (h.flags & fe::kFlagLogprobs) ? (int32_t)std::min<uint32_t>(h.n_top_logprobs, model::ops::kTopLogprobs) : 0;
    // stack4: a request that wants logprobs keeps the full head (the certified head gives the argmax, not the partition sum)
    if ((h.flags & fe::kFlagLogprobs) && f.sp.n_top < 1) f.sp.n_top = 1;
    {  // stack4 (DSGB10_FORCE_NTOP, measurement only): every request's rows carry their top logprobs in SampleOut (the step log)
      static const int force_ntop = getenv("DSGB10_FORCE_NTOP") ? atoi(getenv("DSGB10_FORCE_NTOP")) : 0;
      if (force_ntop > 0) f.sp.n_top = std::min(force_ntop, (int)model::ops::kTopLogprobs);
    }
    f.sp.seed = (h.flags & fe::kFlagSeed) ? h.seed : rng_();
    flying_.insert(h.session_id);
    reads_.emplace_back();
    const auto it = std::prev(reads_.end());
    it->f = std::move(f);
    begin(*it, {});
    if (!whole(*it)) return;  // a long read: its chunks take their turns (weave)
    const bool had_decoders = !rot_.empty();
    const bool did_prefill = it->n - it->q > o_.small_rows;
    while (!chunk(*it, had_decoders)) {
    }
    settle(it);  // it decodes in the next run, first
    if (had_decoders && did_prefill && o_.weave_ms > 0) yield_decode_ = true;
  }

  // Adaptive chunk size: full prefill_rows (or paired 2x when idle CED) vs bounded weave_rows while decoding.
  int active_chunk_rows(bool has_decoders) const {
    if (o_.weave_ms > 0 && o_.ced && o_.weave_rows > 0 && has_decoders)
      return std::min(o_.weave_rows, o_.prefill_rows);
    if (!has_decoders && o_.ced) return m_.prefill_paired_rows();
    return o_.prefill_rows;
  }

  static int pf_slice_mask() {
    static const int mask = [] {
      const char* v = std::getenv("DSGB10_PF_SLICE");
      return v ? std::atoi(v) : 7;
    }();
    return mask;
  }

  static bool pf_deadline_on() {
    static const bool on = !std::getenv("DSGB10_PF_DEADLINE") || std::atoi(std::getenv("DSGB10_PF_DEADLINE")) != 0;
    return on;
  }
  static bool pf_due_first_on() {
    static const bool on = !std::getenv("DSGB10_PF_DUE_FIRST") || std::atoi(std::getenv("DSGB10_PF_DUE_FIRST")) != 0;
    return on;
  }

  static uint32_t pf_target_us() {
    static const uint32_t v =
        std::getenv("DSGB10_PF_TARGET_US") ? (uint32_t)std::max(30000, std::atoi(std::getenv("DSGB10_PF_TARGET_US"))) : 96000u;
    return v;
  }

  static uint32_t pf_guard_us() {
    static const uint32_t v =
        std::getenv("DSGB10_PF_GUARD_US") ? (uint32_t)std::max(0, std::atoi(std::getenv("DSGB10_PF_GUARD_US"))) : 6000u;
    return v;
  }

  double oldest_live_decode_enqueue_s() const {
    double oldest = 0.0;
    for (const Flight& f : rot_) {
      if (f.last_token_enqueue_s > 0.0 && (oldest == 0.0 || f.last_token_enqueue_s < oldest))
        oldest = f.last_token_enqueue_s;
    }
    return oldest > 0.0 ? oldest : last_decode_out_s_;
  }

  // Installed image rows are shared across slots until end(). Fully reused images need no rows.
  // Global --exact also runs whole: chunk sizes can affect whether the tail uses a decode step.
  bool whole(const Read& r, bool has_decoders) const {
    if (!weave::can_interleave(o_.weave_ms, o_.ced, r.owns_images)) return true;
    // With active decoders, route CED reads through weave() so encoder chunks and CED replay
    // interleave with decode turns instead of running back-to-back.
    if (has_decoders && r.ced) return false;
    // v8 Bet 1 (bit 1): with active decoders, route 9..127 row exact text prompts through weave()
    // so they slice across layer boundaries [0,10)[10,20)[20,30)[30,40) instead of blocking decode.
    if (has_decoders && !r.ced && (pf_slice_mask() & 1) && r.n - r.q > o_.small_rows) return false;
    if (ws_.decode_due && has_decoders) return false;
    return r.n - r.q <= active_chunk_rows(has_decoders);
  }
  bool whole(const Read& r) const { return whole(r, !rot_.empty()); }

  bool pending_admission() const {
    // A dynamic waiter's capacity changes when a flight finishes or is
    // cancelled. Both paths already pause the batch to reconsider the queue.
    // A cancelled head may be hiding a smaller request that already fits.
    return !ready_.empty() || io_.submit_waiting() ||
           (!wait_.empty() && (!m_.kv_blocks() || Io::cancelled(wait_.front())));
  }

  // With reads in progress: a chunk of one of them, then a run of the requests decoding that the
  // interleave pauses after weave_ms (run, due), and so on (weave.h: which read, and what is next); the
  // loop takes the front-end's frames between the two, so a request that arrives waits for one chunk at
  // most.
  void weave() {
    if (ws_.decode_due) {
      if (!rot_.empty()) {
        run();
        return;
      }
      ws_.decode_due = false;
    }
    const bool has_decoders = !rot_.empty();
    if (owner_.active) {
      auto it = reads_.begin();
      for (; it != reads_.end(); ++it)
        if (it->serial == owner_.serial) break;
      if (it == reads_.end()) die("serve: slice owner serial=%llu missing from reads_", (unsigned long long)owner_.serial);
      if (step_owner(*it, false)) settle(it);
      return;
    }
    if (pending_replay_serial_ != 0) {
      auto it = reads_.begin();
      for (; it != reads_.end(); ++it)
        if (it->serial == pending_replay_serial_) break;
      if (it == reads_.end()) {
        pending_replay_serial_ = 0;
        return;
      }
      ws_.decode_due = true;
      if (chunk(*it, has_decoders)) settle(it);
      return;
    }
    const auto it = ws_.chunk_to(reads_.begin(), reads_.end(), active_chunk_rows(has_decoders));
    if (chunk(*it, has_decoders)) settle(it);
  }

  // Finish any in-progress sliced prefill piece before shutdown (g_stop) so all 4 ranks stay
  // synchronized and no partial KV rings or snapshots are ever persisted by keep().
  void drain_owner_for_stop() {
    if (!owner_.active) return;
    owner_.cancelled = true;
    auto it = reads_.begin();
    for (; it != reads_.end(); ++it)
      if (it->serial == owner_.serial) break;
    if (it == reads_.end()) die("serve: stop drain missing owner serial=%llu", (unsigned long long)owner_.serial);
    while (owner_.active) {
      if (step_owner(*it, true)) {
        settle(it);
        break;
      }
    }
  }

  // A read that is over (chunk said so, or its client cancelled): its first token, and the flight decodes
  // in the next run, first, unless that ended it.
  void settle(std::list<Read>::iterator it) {
    const bool on = end(*it);
    Flight f = std::move(it->f);
    reads_.erase(it);
    if (!on) return;
    f.t_paused = now_s();
    rot_.push_front(std::move(f));
  }

  // Read r's prompt run in a slot, in three parts: begin (the slot, the plan, the state operations and the
  // prompt's tokens), chunk until it says the read is over, end (the first token). The flight's first run
  // (resume false), or the resume of a request whose session lost its slot, which runs the prompt and the
  // tokens sent so far (the session holds them: it restarts at their last position, exact continuation, one
  // row; `keep`: the sessions whose slots it may not take). Either way end sends a token, the flight's next
  // to feed, and leaves its session live in the slot. The sampler's noise is a function of the seed and the
  // position, so a request run in pieces samples what a single run would. Other requests' commands may run
  // between the three parts and between chunks (Read); nothing but the read's own chunks touches its slot's
  // state, but for a fork of its session, which saves what the read has reached.
  // begin: false when the request ended here (a resume cancelled, or out of context).
  bool begin(Read& r, const std::set<uint64_t>& keep) {
    Flight& f = r.f;
    const bool resume = r.resume;
    const fe::SubmitHeader& h = f.rq.h;
    const double t0 = now_s();
    r.t0 = t0;
    ws_.admit(r);
    std::vector<int32_t>& cont = r.cont;
    if (resume) {
      if (Io::cancelled(f.rq)) return ended(f, fe::kCancelled);
      cont.reserve(f.rq.prompt.size() + f.out.size());
      cont.assign(f.rq.prompt.begin(), f.rq.prompt.end());
      cont.insert(cont.end(), f.out.begin(), f.out.end());
      if ((int)cont.size() >= o_.max_ctx) return ended(f, fe::kContext);
    }
    const std::vector<int32_t>& prompt = resume ? cont : f.rq.prompt;
    const int n = (int)prompt.size();
    Turn& tu = r.tu();  // the log splits a request's first run
    forget_evicted();
    // Victim saves can spill the source. Restore it only after those saves.
    const int reserved = m_.kv_blocks() ? reserve_blocks(f.rq) : -1;
    unspill(h, prompt);

    // ---- the slot, where the state comes from, and from which position on it is computed
    Session* S = find(h.session_id);
    Session* src = S;
    uint64_t src_id = h.session_id;
    if (!S && h.base_session_id) src = find(h.base_session_id), src_id = h.base_session_id;
    // the session's own slot. A fork takes its base's when no request of the base is in flight: the base's
    // state goes to the store, and the fork goes on from it in place. A base in flight keeps its slot; its
    // state goes to the store, and the fork starts from there in a slot of its own.
    const int need = need_clamped(f.rq);
    int s = S ? S->slot : -1;
    if (s >= 0 && !fits(s, need)) persist_slot(s, true), s = -1;  // a small slot: the session moves to a big one
    if (!S && src && src->slot >= 0) {
      if (!flying_.count(src_id) && fits(src->slot, need)) s = src->slot;
      else persist_slot(src->slot, false);
    }
    if (s < 0) s = reserved >= 0 ? reserved : pick_slot(keep, need);
    if (reserved >= 0 && s != reserved) die("serve: invalid KV target");
    if (s < 0) die("serve: no slot for request %llu", (unsigned long long)h.req_id);  // admit() saw one
    const bool src_live = src && src->slot == s;
    const int p = src ? std::min(lcp(src->hist, prompt), n - 1) : 0;
    const Plan pl = src ? choose(*src, src_live, p, n) : Plan{};
    const int q = pl.q;
    r.src_pf = src ? src->pf : 0;  // WARM: the source's prefill frontier (S may be src: read it now)
    r.all_pf = true;               // every row of this run went through the prefill path
    NVTX_RANGE("req %llu new %d ctx %d %s", (unsigned long long)h.req_id, n - q, n, kHow[pl.how]);
    if (!resume) {
      f.q = q, f.pl = pl;
      // where the state came from, for the log (counts only), and why a start is cold: no base named
      // (the front-end found no session to continue), a session or base this engine does not hold (lost
      // at a restart, or evicted), or a common prefix short of every restart point of the one it holds.
      // A request's first run only: a resume continues from the session's own end.
      char from[192];
      if (!src) {
        if (h.base_session_id)
          std::snprintf(from, sizeof from, "a fork of %016llx, which this engine does not hold",
                        (unsigned long long)h.base_session_id);
        else
          std::snprintf(from, sizeof from, "no base named, and this engine does not hold the session");
      } else {
        const int k = S ? std::snprintf(from, sizeof from, "its own history: common prefix %d ids", p)
                        : std::snprintf(from, sizeof from, "a fork of %016llx: common prefix %d ids",
                                        (unsigned long long)h.base_session_id, p);
        if (pl.how == kCold && k > 0 && k < (int)sizeof from) {
          const int fr = first_restart(*src);
          if (fr < 0) std::snprintf(from + k, sizeof from - k, ", and it has no restart point");
          else if (p < fr) std::snprintf(from + k, sizeof from - k, ", under its first restart point %d", fr);
          else std::snprintf(from + k, sizeof from - k, ", and no restart point up to it is usable");
        }
      }
      std::printf("serve: req %llu restart: %s; reused %d (%s)\n", (unsigned long long)h.req_id, from, q, kHow[pl.how]);
    }
    std::vector<StateOp> v;
    if (slot_[s] && slot_[s] != h.session_id) {  // the slot's session (a fork's base too) keeps its state in the store
      if (Session* y = find(slot_[s])) {
        persist_ops(*y, v);
        y->slot = -1;
      }
      slot_[s] = 0;
    }
    if (!S) {
      Session ns;
      ns.h = next_h_++;
      S = &sess_.emplace(h.session_id, std::move(ns)).first->second;
    }
    if (src) {
      if (!src_live && q > 0) v.push_back({kStLoad, src->h, q, 0});
      if (pl.how == kSnap) v.push_back({kStRestore, src->h, pl.snap, 0});
      if (pl.how == kEnd) v.push_back({kStRestoreEnd, src->h, 0, 0});
      if (src != S) {
        if (q > 0) v.push_back({kStCopySnaps, src->h, S->h, q});  // a cold fork leaves its base on disk
      } else {
        // Drop(0) leaves a disk session that the next save would unspill.
        v.push_back({q ? kStDrop : kStFree, S->h, q, 0});
      }
    }
    // the new live state's exact ranges
    if (pl.how == kCold) S->lo = S->clo = S->w = 0;
    else if (pl.how == kSnap) S->lo = pl.snap - 128, S->clo = q, S->w = q;
    else if (pl.how == kEnd) S->lo = src->end_lo, S->clo = src->end_clo, S->w = src->end_w;
    else S->lo = src->lo, S->clo = src->clo, S->w = src->w;
    slot_[s] = h.session_id;
    S->slot = s;
    S->reserved_tokens = need;
    S->prompt_end = n;
    S->used = ++clock_;
    S->t_used = unix_now();
    S->hist.assign(prompt.begin(), prompt.begin() + q);
    if (S->pe_snap > q) S->pe_snap = -1;  // dropped
    // CED: S's encoder-only snapshots up to q (a fork's are src's), where its decoder rings are valid
    if (src && src != S) S->enc_snaps = src->enc_snaps;
    S->enc_snaps.erase(std::remove_if(S->enc_snaps.begin(), S->enc_snaps.end(), [q](int x) { return x > q; }),
                       S->enc_snaps.end());
    S->dec_lo = !src || pl.how == kCold ? 0
                : pl.how == kSnap       ? std::max(0, q - 127)
                : pl.how == kEnd        ? src->end_dec_lo
                                        : src->dec_lo;
    const bool ced = o_.ced && n - q >= kReplay;  // else an exact continuation
    if (ced) S->dec_lo = kNever;                  // until the replay has run

    // ---- the prompt's tokens (Engram hashes 3 positions back), with the state operations, in the slot
    {
      Cmd c{};
      c.op = kCmdTokens;
      c.slot = s;
      // copy drafts (server/copy.h): every rank's matcher reads the whole prompt, so it goes from position 0
      static const bool copy_on = CopyKnobs::get().on && m_.spec_copy();
      c.pos0 = copy_on ? 0 : std::max(0, q - 3);
      // copy drafts (DSGB10_COPY_DELTA): every rank's history of the slot is this rank's (the same commands and steps); what
      // it holds of the prompt already is not sent again: from the first token that differs, at most q - 3 (the start
      // without copy drafts). A slot that held another sequence gets the whole prompt.
      static const bool delta_on = copy_on && CopyKnobs::get().delta;
      if (delta_on) {
        const std::vector<int32_t>& hh = m_.history(s);
        const int lim = std::min<int>((int)hh.size(), std::max(0, q - 3));
        int L = 0;
        if (f.rq.spans.empty()) {
          while (L < lim && hh[L] == prompt[L]) ++L;
        } else {  // vision: the history holds -1 at image positions
          std::vector<int32_t> w(prompt.begin(), prompt.begin() + lim);
          for (const fe::ImageSpan& sp : f.rq.spans)
            for (int k = sp.start; k < (int)(sp.start + sp.rows) && k < lim; ++k) w[k] = -1;
          while (L < lim && hh[L] == w[L]) ++L;
        }
        c.pos0 = L;
        c.delta = 1;
        c.hist_hash = copy_hist_hash(hh.data(), L);
      }
      c.n = n - c.pos0;
      c.n_pred = copy_on ? (int)f.rq.pred.size() : 0;
      if (v.size() > (size_t)kMaxOps) die("serve: %zu state operations for one command", v.size());
      c.n_ops = (int)v.size();
      std::copy(v.begin(), v.end(), c.ops);
      tu = Turn{};
      if (!resume && o_.profile_from_req && h.req_id == o_.profile_from_req && !g_prof) {
        c.flags |= model::kFlagProfile;  // the other ranks open it too (cmd.cpp follow)
        CUDA_CHECK(cudaProfilerStart());
        g_prof = true;
      }
      if (mark_read_) mark_read_->ops_gpu_ms = m_.mark_ms(0, 1);  // a read in progress: its marks go
      mark_read_ = &r;
      m_.mark(0);
      issue(c);
      m_.mark(1);
      std::vector<int32_t> t(prompt.begin() + c.pos0, prompt.end());
      for (const fe::ImageSpan& sp : f.rq.spans)  // vision: image positions are dead to Engram (-1)
        for (int k = std::max<int>(sp.start, c.pos0); k < (int)(sp.start + sp.rows); ++k) t[k - c.pos0] = -1;
      bcast_payload(ring_, t.data(), t.size() * 4, 0);
      m_.set_tokens(c.pos0, c.n, t.data());
      if (copy_on) {  // the request's prediction, to every rank (none: the slot's earlier one is dropped)
        if (c.n_pred > 0) bcast_payload(ring_, f.rq.pred.data(), f.rq.pred.size() * 4, 0);
        set_prediction(s, f.rq.pred.data(), c.n_pred);
      }
      // Recompute on every begin, including a resume that lost its session.
      r.owns_images = !f.rq.spans.empty() && images(f.rq, q);
      tu.ops_ms = 1e3 * (now_s() - (resume ? t0 : f.t_start));
    }
    r.n = n, r.q = r.pos = q, r.slot = s, r.ced = ced;
    r.t_chunk = now_s();
    return true;
  }

  // Execute one layer slice of the currently owned interruptible prefill piece.
  // Returns true when the read itself is finished (sampled, or finished-on-cancel) and ready to settle().
  bool step_owner(Read& r, bool draining_stop) {
    Flight& f = r.f;
    const std::vector<int32_t>& prompt = r.prompt();
    const int n = r.n, s = r.slot;
    Session* S = find(f.rq.h.session_id);
    if (!S || S->slot != s || (int)S->hist.size() != r.pos)
      die("serve: req %llu: owner session mismatch in slot %d at pos %d", (unsigned long long)f.rq.h.req_id, s, r.pos);
    if (Io::cancelled(f.rq)) owner_.cancelled = true;
    Turn& tu = r.tu();
    r.idle_s += now_s() - r.t_chunk;
    const int lbeg = owner_.next_layer;
    const int lend = draining_stop || rot_.empty()
                         ? owner_.end_layer
                         : model::next_slice_end(owner_.ced, owner_.replay, lbeg, owner_.rows);
    if (!draining_stop && !rot_.empty() && pf_deadline_on()) {
      const double old = oldest_live_decode_enqueue_s();
      if (old > 0.0) {
        deadline_.pending = true;
        deadline_.oldest_enqueue_s = old;
      }
    }
    const bool first_slice = owner_.replay ? (lbeg == 20) : (lbeg == 0);
    const bool last_slice = (lend == owner_.end_layer);
    Cmd c{};
    c.op = kCmdPrefill;
    c.slot = s;
    c.pos0 = owner_.pos;
    c.rows = owner_.rows;
    c.sp = f.sp;
    c.handle = S->h;
    c.pf_lbeg = lbeg;
    c.pf_lend = lend;
    c.n_snaps = owner_.n_snaps;
    std::copy(owner_.snaps, owner_.snaps + owner_.n_snaps, c.snaps);
    if (owner_.replay) {
      c.flags = kPfCed | kPfReplayOnly | (last_slice ? kPfSample : 0);
    } else {
      const bool do_sample = last_slice && owner_.pc_last && !owner_.split_replay && !owner_.cancelled;
      c.flags = (do_sample ? kPfSample : 0) | (owner_.ced ? kPfCed : 0) |
                ((first_slice && owner_.pc_fresh) ? kPfFresh : 0);
      c.next = (last_slice && !owner_.cancelled) ? owner_.next_rows : 0;
    }
    uint64_t k = ~0ull;
    {
      WatchdogGuard wd_guard(wd_);
      issue(c);
      k = run_prefill(m_, c);
      if (!last_slice) {
        m_.drain();
        tu.add_split(m_);
      } else {
        if (k != ~0ull) r.first = m_.wait(k), r.first_row = 0;
        if (owner_.replay) {
          if (owner_.cancelled) m_.drain();
          else tu.pending = true;
        } else {
          if (!owner_.pc_last || owner_.split_replay || owner_.cancelled) {
            m_.drain();
            tu.add_split(m_);
          } else {
            tu.pending = true;
          }
        }
      }
    }
    if (!last_slice) {
      owner_.next_layer = lend;
      if (!draining_stop) ws_.decode_due = true;
      r.t_chunk = now_s();
      return false;
    }
    // Terminal slice completed: commit logical chunk state once.
    const bool was_replay = owner_.replay;
    const bool was_ced = owner_.ced;
    const bool was_split_replay = owner_.split_replay;
    const bool was_cancelled = owner_.cancelled;
    if (was_replay) {
      owner_ = SliceOwner{};
      r.replay_pending = false;
      r.replay_done = !was_cancelled;
      if (pending_replay_serial_ == r.serial) pending_replay_serial_ = 0;
      if (!draining_stop && !rot_.empty() && pf_deadline_on()) ws_.decode_due = true;
      return true;
    }
    for (int i = 0; i < owner_.n_snaps; ++i) {
      if (was_ced && owner_.snaps[i] < n) S->enc_snaps.push_back(owner_.snaps[i]);
      else if (was_split_replay && owner_.snaps[i] == n) r.end_snap = true;
    }
    ++tu.chunks;
    S->prefilled(owner_.pos, owner_.rows);
    S->hist.insert(S->hist.end(), prompt.begin() + owner_.pos, prompt.begin() + owner_.pos + owner_.rows);
    r.pos += owner_.rows;
    ws_.pf = owner_.pf_after;
    owner_ = SliceOwner{};
    if (was_cancelled) {
      r.replay_done = false;
      if (!draining_stop && !rot_.empty() && pf_deadline_on()) ws_.decode_due = true;
      return true;
    }
    if (r.pos == n) {
      if (was_split_replay) {
        r.replay_pending = true;
        pending_replay_serial_ = r.serial;
        ws_.decode_due = true;
        r.t_chunk = now_s();
        return false;
      }
      r.replay_done = true;
      if (!draining_stop && !rot_.empty() && pf_deadline_on()) ws_.decode_due = true;
      return true;
    }
    ws_.decode_due = true;
    r.t_chunk = now_s();
    return false;
  }

  // The next chunk of r's read, of at most prefill_rows rows; a short remainder as one step. With it, at
  // once, what may not be parted from it (weave.h). True when the read is over: its last chunk ran (its
  // sample: r.first), or its client cancelled.
  bool chunk(Read& r, bool has_decoders) {
    if (owner_.active && owner_.serial == r.serial) return step_owner(r, false);
    Flight& f = r.f;
    const std::vector<int32_t>& prompt = r.prompt();
    const int n = r.n, s = r.slot, lvl = reuse_exact();
    const bool ced = r.ced, resume = r.resume;
    Session* S = find(f.rq.h.session_id);
    if (!S || S->slot != s || (int)S->hist.size() != r.pos)
      die("serve: req %llu: its session is not in slot %d at position %d as its read left it",
          (unsigned long long)f.rq.h.req_id, s, r.pos);
    Turn& tu = r.tu();
    r.idle_s += now_s() - r.t_chunk;
    if (r.replay_pending) {
      if (Io::cancelled(f.rq)) return true;
      if (has_decoders && (pf_slice_mask() & 4) && !owner_.active) {
        owner_ = SliceOwner{};
        owner_.active = true;
        owner_.serial = r.serial;
        owner_.replay = true;
        owner_.ced = true;
        owner_.pos = n;
        owner_.rows = kReplay;
        owner_.next_layer = 20;
        owner_.end_layer = model::kLayers;
        if (r.end_snap) owner_.snaps[owner_.n_snaps++] = n;
        r.t_chunk = now_s();
        return step_owner(r, false);
      }
      Cmd c{};
      c.op = kCmdPrefill;
      c.slot = s;
      c.pos0 = n;
      c.rows = kReplay;
      c.flags = kPfCed | kPfSample | kPfReplayOnly;
      c.sp = f.sp;
      c.handle = S->h;
      if (r.end_snap) c.snaps[c.n_snaps++] = n;
      {
        WatchdogGuard wd_guard(wd_);
        issue(c);
        const uint64_t k = run_prefill(m_, c);
        if (k != ~0ull) r.first = m_.wait(k), r.first_row = 0;
        tu.pending = true;
      }
      r.replay_pending = false;
      r.replay_done = true;
      if (pending_replay_serial_ == r.serial) pending_replay_serial_ = 0;
      return true;
    }
    for (;;) {
      if (Io::cancelled(f.rq)) return true;
      const int pos = r.pos;
      const int base_cr = active_chunk_rows(has_decoders);
      int cr = (has_decoders && ced) ? weave::ced_chunk_rows(r.n - pos, base_cr, kReplay) : base_cr;
      weave::Last pf_copy = ws_.pf;
      const weave::Piece pc = weave::piece(r, pf_copy, cr, kReplay);
      const int R = pc.rows;
      const bool last = pc.last;
      const bool split_replay = has_decoders && ced && last && o_.weave_ms > 0;
      bool img = false;  // vision: rows of an image span take the chunk path (the step path has no injection)
      for (const fe::ImageSpan& sp : f.rq.spans) img = img || weave::needs_image_rows(sp.start, sp.rows, pos);
      const bool step_ok = resume || lvl < 1 || n <= o_.small_rows;
      const bool use_rows_step = R <= o_.small_rows && !ced && !img && step_ok;
      const int smask = pf_slice_mask();
      const bool want_slice = has_decoders && !use_rows_step && !r.owns_images && !owner_.active &&
                              ((ced && (smask & 2)) || (!ced && (smask & 1) && R > o_.small_rows));
      if (want_slice) {
        owner_ = SliceOwner{};
        owner_.active = true;
        owner_.serial = r.serial;
        owner_.replay = false;
        owner_.ced = ced;
        owner_.split_replay = split_replay;
        owner_.pc_last = last;
        owner_.pc_fresh = pc.fresh;
        owner_.pc_more = pc.more;
        owner_.pos = pos;
        owner_.rows = R;
        const int rest = n - pos - R;
        const int next_cr = (has_decoders && ced) ? weave::ced_chunk_rows(rest, base_cr, kReplay) : base_cr;
        owner_.next_rows = pc.lookahead && (rest > o_.small_rows || ced || !step_ok) ? std::min(next_cr, rest) : 0;
        owner_.next_layer = 0;
        owner_.end_layer = ced ? 20 : model::kLayers;
        owner_.pf_after = pf_copy;
        for (int sn = (pos / o_.snap_every + 1) * o_.snap_every; sn <= pos + R; sn += o_.snap_every)
          if (sn >= 128 && owner_.n_snaps < kMaxSnaps && (!o_.snap_thin || keep_snap(sn, n, o_.snap_every)))
            owner_.snaps[owner_.n_snaps++] = sn;
        r.t_chunk = now_s();
        return step_owner(r, false);
      }
      ws_.pf = pf_copy;
      Cmd c{};
      c.slot = s;
      c.pos0 = pos;
      c.rows = R;
      c.sp = f.sp;
      c.handle = S->h;
      for (int sn = (pos / o_.snap_every + 1) * o_.snap_every; sn <= pos + R; sn += o_.snap_every)
        if (sn >= 128 && c.n_snaps < kMaxSnaps && (!o_.snap_thin || keep_snap(sn, n, o_.snap_every)))
          c.snaps[c.n_snaps++] = sn;  // none that the prompt's end would thin at once
      {
        WatchdogGuard wd_guard(wd_);
        // WARM: a prompt's remainder keeps the prefill path. INTEG: except a prompt of at most --small-rows positions, which a
        // cold run computes as one decode step (so with the level on, a cold short prompt still gives today's reply)
        if (use_rows_step) {
          r.all_pf = false;
          c.op = kCmdRows;
          std::copy(prompt.begin() + pos, prompt.begin() + pos + R, c.tokens);
          issue(c);
          const uint64_t k = run_rows(m_, c);
          r.first = m_.wait(k);
          tu.rows_ms += m_.last_gpu_ms();
          r.first_row = R - 1;
          S->w = std::max(S->w, pos + R + (m_.spec() ? std::max(dspark::draft_rows(), dspark::draft_rows_batch()) : 0));  // its draft's block keys
        } else {
          c.op = kCmdPrefill;
          c.flags = ((last && !split_replay) ? kPfSample : 0) | (ced ? kPfCed : 0) | (pc.fresh ? kPfFresh : 0);
          const int rest = n - pos - R;
          // The next chunk's Engram lookups start now, when it comes next (weave.h): they run while this
          // chunk computes. A run of the requests decoding may come between the two; they are done by then.
          const int next_cr = (has_decoders && ced) ? weave::ced_chunk_rows(rest, base_cr, kReplay) : base_cr;
          c.next = pc.lookahead && (rest > o_.small_rows || ced || !step_ok) ? std::min(next_cr, rest) : 0;
          for (int i = 0; i < c.n_snaps; ++i) {
            if (ced && c.snaps[i] < n) S->enc_snaps.push_back(c.snaps[i]);  // the replay covers only one at n
            else if (split_replay && c.snaps[i] == n) r.end_snap = true;
          }
          issue(c);
          const uint64_t k = run_prefill(m_, c);
          if (k != ~0ull) r.first = m_.wait(k), r.first_row = 0;
          if (!last || split_replay) m_.drain();  // the last chunk's tail (the draft windows' seeding) drains after tok0 is out
          if (!last || split_replay) tu.add_split(m_);
          else tu.pending = true;
          ++tu.chunks;
          S->prefilled(pos, R);
        }
      }
      S->hist.insert(S->hist.end(), prompt.begin() + pos, prompt.begin() + pos + R);
      r.pos += R;
      if (r.pos == n) {
        if (split_replay) {
          r.replay_pending = true;
          pending_replay_serial_ = r.serial;
          r.t_chunk = now_s();
          return false;
        }
        r.replay_done = true;
        return true;
      }
      if (!pc.more) break;
    }
    r.t_chunk = now_s();
    return false;
  }

  // The end of r's read: its first token (the flight's next to feed) sent, the last chunk's tail drained,
  // the snapshot at the prompt's end. False when that token (or a cancel) ended the request.
  bool end(Read& r) {
    Flight& f = r.f;
    const bool resume = r.resume, ced = r.ced, cancelled = !r.replay_done;
    if (pending_replay_serial_ == r.serial) pending_replay_serial_ = 0;
    const fe::SubmitHeader& h = f.rq.h;
    const int n = r.n, q = r.q, pos = r.pos, s = r.slot;
    Turn& tu = r.tu();
    Session* S = find(h.session_id);
    if (!S || S->slot != s) die("serve: req %llu: its session left slot %d during its read", (unsigned long long)h.req_id, s);
    if (mark_read_ == &r) {  // else another read's begin took the marks, and read this one's
      if (!cancelled) r.ops_gpu_ms = m_.mark_ms(0, 1);
      mark_read_ = nullptr;
    }
    if (!resume && r.idle_s >= 0.005)
      std::printf("serve: req %llu read: %d rows in %d chunks, %.1f ms between them (other requests' reads and "
                  "decode steps)\n", (unsigned long long)h.req_id, pos - q, tu.chunks, 1e3 * r.idle_s);
    if (r.owns_images) {  // only the installing read clears the rows, including on cancel
      Cmd c{};
      c.op = kCmdImages;
      c.n = 0;
      issue(c);
      m_.set_images(0, nullptr, nullptr, nullptr);
      r.owns_images = false;
    }
    // WARM: [0, pos) is the prefill path's when this run was, from a restart at or below the source's frontier
    S->pf = r.all_pf && q <= r.src_pf ? pos : std::min(r.src_pf, q);
    const double t_first = now_s();
    if (resume) f.resume_s += t_first - r.t0;
    else f.t_first = t_first;
    if (ced && !cancelled) S->dec_lo = n - kReplay;
    auto drain = [&] {
      WatchdogGuard wd_guard(wd_);
      m_.drain();
    };
    if (cancelled || Io::cancelled(f.rq)) {
      drain();
      if (r.end_snap && !r.replay_done) {
        Cmd c{};
        c.op = kCmdState;
        c.slot = s;
        c.ops[c.n_ops++] = {kStDropSnap, S->h, n, 0};
        issue(c);
      }
      return ended(f, fe::kCancelled);
    }

    // ---- the token, the next to feed; then the last chunk's tail drains
    if (r.first.row[r.first_row].flags & model::ops::kSampBad) {
      std::fprintf(stderr, "ERROR: uncertified/numerical first token for req=%llu (flags=0x%x); aborting request\n",
                   (unsigned long long)f.rq.h.req_id, r.first.row[r.first_row].flags);
      drain();
      if (r.end_snap && !r.replay_done) {
        Cmd c{};
        c.op = kCmdState;
        c.slot = s;
        c.ops[c.n_ops++] = {kStDropSnap, S->h, n, 0};
        issue(c);
      }
      return ended(f, fe::kError);
    }
    const int32_t tok0 = r.first.row[r.first_row].token;
    tokens(f.rq, r.first, r.first_row);
    f.last_token_enqueue_s = now_s();
    f.out.push_back(tok0);
    drain();
    tu.ops_gpu_ms = r.ops_gpu_ms;
    if (tu.pending) tu.add_split(m_);  // the last chunk's
    tu.tail_ms = 1e3 * (now_s() - t_first);
    // the window snapshot at the prompt's end (a first run's): a later request that keeps the prompt but
    // not what was generated after it (an agent dropping the reasoning, say) restarts there
    if (!resume && n >= 128 && n % o_.snap_every != 0 && n != S->pe_snap) {
      Cmd c{};
      c.op = kCmdState;
      c.slot = s;
      if (S->pe_snap >= 0) c.ops[c.n_ops++] = {kStDropSnap, S->h, S->pe_snap, 0};
      c.ops[c.n_ops++] = {kStSnap, S->h, n, 0};
      S->pe_snap = n;
      issue(c);
    }
    if (stop_id(f, tok0)) return ended(f, fe::kStop);
    if ((int)f.out.size() >= (int)h.max_new_tokens) return ended(f, fe::kLength);
    return true;
  }

  // Vision: rq's spans and rows to every rank (kCmdImages), for the prefill chunks that follow. A span that
  // ends at or before q is already in the slot's state - the plan reused it - so its rows are neither sent
  // nor injected: a turn that re-sends the figures of its transcript then costs no ring traffic at all
  // (73 MB, ~1.5 s for ten images before this). The rows of the rest go out as one block, in span order.
  // True only when this read installed shared model state.
  bool images(const Request& rq, int q) {
    std::vector<size_t> keep;
    std::vector<size_t> offs(rq.spans.size());  // each span's rows' offset in rq.img
    size_t acc = 0, rows = 0;
    for (size_t i = 0; i < rq.spans.size(); ++i) {
      const fe::ImageSpan& sp = rq.spans[i];
      offs[i] = acc, acc += sp.rows;
      if (weave::needs_image_rows(sp.start, sp.rows, q)) keep.push_back(i), rows += sp.rows;
    }
    if (keep.empty()) {
      std::printf("serve: req %llu images: %zu spans, all within the reused %d tokens, nothing to send\n",
                  (unsigned long long)rq.h.req_id, rq.spans.size(), q);
      return false;
    }
    const double t0 = now_s();
    Cmd c{};
    c.op = kCmdImages;
    c.n = (int)keep.size();
    issue(c);
    std::vector<int32_t> lh(2 * keep.size());
    std::vector<uint16_t> buf;
    buf.reserve(rows * fe::kImageDim);
    for (size_t k = 0; k < keep.size(); ++k) {
      const fe::ImageSpan& sp = rq.spans[keep[k]];
      lh[k] = (int32_t)sp.start, lh[keep.size() + k] = (int32_t)(sp.start + sp.rows);
      const uint16_t* a = rq.img.data() + offs[keep[k]] * fe::kImageDim;
      buf.insert(buf.end(), a, a + (size_t)sp.rows * fe::kImageDim);
    }
    bcast_payload(ring_, lh.data(), lh.size() * 4, 0);
    bcast_payload(ring_, buf.data(), buf.size() * 2, 0);
    m_.set_images(c.n, lh.data(), lh.data() + c.n, buf.data());
    std::printf("serve: req %llu images: %d of %zu spans, %zu rows, sent to every rank in %.1f ms\n",
                (unsigned long long)rq.h.req_id, c.n, rq.spans.size(), buf.size() / fe::kImageDim,
                1e3 * (now_s() - t0));
    return true;
  }

  bool ended(Flight& f, uint32_t why) {
    finish(f, why);
    return false;
  }
  static bool stop_id(const Flight& f, int32_t t) { return std::count(f.rq.stop.begin(), f.rq.stop.end(), t) > 0; }

  // Positions a request may reach: its prompt and every token it may generate (the slot must hold them).
  static int need_of(const Request& rq) {
    return (int)std::min<int64_t>((int64_t)rq.prompt.size() + rq.h.max_new_tokens, INT32_MAX / 2);
  }
  int need_of(const Flight& f) const { return std::min(need_of(f.rq), o_.max_ctx); }
  int need_clamped(const Request& rq) const { return std::min(need_of(rq), o_.max_ctx); }
  // Active reads and decoders retain enough space for the entire request.
  // Only completed sessions are reclaimable. Repacking preserves other
  // sessions and their snapshots even when no single free gap is big enough.
  model::BlockPlan block_plan(const Request& rq) const {
    const int tokens = o_.max_ctx / model::kUnitMul;
    model::BlockPool pool{int(slot_.size()), m_.kv_blocks()};
    int own = -1, base = -1;
    for (int s = 0; s < pool.slots; ++s) {
      const uint64_t id = slot_[s];
      if (!id) continue;
      const auto& x = sess_.at(id);
      if (id == rq.h.session_id) own = s;
      if (id == rq.h.base_session_id && !flying_.count(id)) base = s;
      const bool pinned = id != rq.h.session_id && flying_.count(id) != 0;
      const int used = pinned ? x.reserved_tokens : int(x.hist.size());
      pool.resident[s] = {m_.block_run(s), model::blocks_for(used, tokens), x.used, pinned};
    }
    const int use = sess_.count(rq.h.session_id) ? own : base;
    return pool.plan(model::blocks_for(need_clamped(rq), tokens), use);
  }

  bool can_admit(const Request& rq) const {
    if (m_.kv_blocks()) return bool(block_plan(rq));
    return pick_slot({}, need_clamped(rq)) >= 0;
  }

  int reserve_blocks(const Request& rq) {
    const auto p = block_plan(rq);
    if (!p) die("serve: lost KV reservation");
    for (int s = 0; s < int(slot_.size()); ++s)
      if (p.evict & (1u << s)) persist_slot(s, true);
    // Persist with the previous map. Never remap until all victims are saved.
    Cmd cmd{};
    cmd.op = kCmdState;
    cmd.blocks = p.next;
    cmd.bind_slot = p.target;
    issue(cmd);
    forget_evicted();
    return p.target;
  }

  bool fits(int s, int need) const { return need <= m_.slot_ctx(s); }
  // A slot for a session that holds none, among those that hold `need` positions (with big slots, the small
  // ones first): a free one; else the least recently used one whose session no request uses (its state goes
  // to the store); else, with time-slicing, the slot of the paused request whose turn comes last. Never the
  // slot of a session in `keep`. -1: none.
  int pick_slot(const std::set<uint64_t>& keep, int need = 0) const {
    const int ns = (int)slot_.size();
    const int big = m_.slot_ctx(0);
    for (int pass = 0; pass < 2; ++pass)  // small slots first (big_slots), so that the big ones stay for long requests
      for (int s = 0; s < ns; ++s)
        if (!slot_[s] && fits(s, need) && (pass == 1 || m_.slot_ctx(s) < big)) return s;
    int best = -1;
    uint64_t used = UINT64_MAX;
    for (int s = 0; s < ns; ++s) {
      if (!fits(s, need) || flying_.count(slot_[s]) || keep.count(slot_[s])) continue;
      const auto it = sess_.find(slot_[s]);
      const uint64_t u = it == sess_.end() ? 0 : it->second.used;
      if (u < used) best = s, used = u;
    }
    if (best >= 0 || o_.slice <= 0) return best;
    for (auto it = rot_.rbegin(); it != rot_.rend(); ++it) {
      const auto x = sess_.find(it->rq.h.session_id);
      if (x != sess_.end() && x->second.slot >= 0 && !keep.count(x->first) && fits(x->second.slot, need))
        return x->second.slot;
    }
    return -1;
  }
  // whether a submit that waits may pause the requests decoding: it can have a slot
  bool admissible() const { return m_.kv_blocks() || o_.slice > 0 || pick_slot({}) >= 0; }

  static constexpr uint32_t kPaused = ~0u, kTurn = ~0u - 1;  // a run's ends that are not the request's

  // the interleave's pause of a run is due (run)
  bool due() const { return weave_until_ > 0 && now_s() >= weave_until_; }
  // A run's end `why` for flight f after `sampled` tokens, with its turn counted (weave.h): a turn that the
  // interleave paused (woven) goes on in the next run, until its tokens add up to a turn's.
  uint32_t turn_end(Flight& f, bool turns, bool /*woven*/, int sampled, uint32_t why) const {
    if (turns && why == kPaused) return weave::turn_spent(f.turn, o_.slice, sampled) ? kTurn : kPaused;
    f.turn = 0;
    return why;
  }

  // A run: the requests at the front of the turns, as many as there are slots, each with its session live
  // in its slot (one that lost its slot resumes first, in a slot taken from a request further back), decode
  // together (batch_loop, a row of each per step) or one alone (the speculative loop, with drafts). Each runs
  // to its end, or until a new request that can have a slot pauses them all (prefill first), or, while
  // requests wait for a slot, for a turn of o_.slice tokens. Then they wait again: the paused ones first, in
  // their order, those whose turn is over last.
  bool run() {  // whether anything ran: a flight was admitted to a slot and decoded
    std::vector<Flight> fl;
    std::set<uint64_t> keep;
    std::deque<Flight> later;  // big_slots: flights that need a big slot while every one is in this run
    while (fl.size() < slot_.size() && !rot_.empty()) {
      Flight f = std::move(rot_.front());
      rot_.pop_front();
      const auto it = sess_.find(f.rq.h.session_id);
      const int need = need_clamped(f.rq);
      const bool live = it != sess_.end() && it->second.slot >= 0 && fits(it->second.slot, need);
      if (!live && (owner_.active || pending_replay_serial_ != 0 || pick_slot(keep, need) < 0)) {
        later.push_back(std::move(f));
        continue;
      }
      f.paused_s += now_s() - f.t_paused;
      if (!live) {  // its session lost its slot: the prompt and the tokens sent so far, read from the store
        f.clear_cont();
        reads_.emplace_back();
        const auto rd = std::prev(reads_.end());
        rd->f = std::move(f);
        rd->resume = true;
        if (!begin(*rd, keep)) {  // it ended
          reads_.erase(rd);
          continue;
        }
        const bool has_dec = !rot_.empty() || !fl.empty();
        if (!whole(*rd, has_dec)) continue;  // a long one (the store lost the session): its chunks take their turns
        while (!chunk(*rd, has_dec)) {
        }
        const bool on = end(*rd);
        f = std::move(rd->f);
        reads_.erase(rd);
        if (!on) continue;
      }
      keep.insert(f.rq.h.session_id);
      fl.push_back(std::move(f));
    }
    for (auto it = later.rbegin(); it != later.rend(); ++it) rot_.push_front(std::move(*it));
    if (fl.empty()) {
      ws_.ran();
      // every flight in the rotation waits for a slot that fits none of them: a request whose need
      // (prompt + max_new_tokens) exceeds every slot's context, or whose session's slot a flying
      // request holds. Only an event can change this (a submit, a release, a cancel), so say so once
      // in a while: otherwise the engine serves, the log is silent, and loop() re-checks the same
      // state as fast as it can on a core of its own.
      if (unix_now() - rot_wait_log_ >= 10.0) {
        int mx = 0;
        for (const Flight& f : rot_) mx = std::max(mx, need_clamped(f.rq));
        rot_wait_log_ = unix_now();
        std::printf("serve: %zu request(s) wait in the rotation: no slot fits (need up to %d positions, the biggest slot holds %d)\n",
                    rot_.size(), mx, m_.slot_ctx(0));
      }
      return false;
    }
    const bool turns = o_.slice > 0 && !rot_.empty();  // requests wait for a slot: a turn each
    std::vector<uint32_t> why(fl.size());
    // the interleave: with reads in progress the run pauses after weave_ms, for a read's next chunk;
    // broadcast a deterministic planned step budget using measured per-batch-size step duration so
    // spec_loop / spec_batch_loop stop ahead-launching on the final planned step without overrunning weave_ms.
    weave_until_ = reads_.empty() ? 0 : now_s() + 1e-3 * o_.weave_ms;
    const int bs = std::min<int>((int)fl.size(), 16);
    const double est_step = weave_step_ms_[bs] > 0 ? weave_step_ms_[bs] : (bs == 1 ? 26.0 : 38.0);
    const int planned_steps = (owner_.active || (pf_deadline_on() && deadline_.pending)) ? 1
                              : !reads_.empty() && o_.weave_ms > 0
                                  ? std::clamp((int)std::lround((double)o_.weave_ms / est_step), 1, 6)
                              : grace_until_ > 0 ? 2
                                                 : 0;
    if (fl.size() == 1) why[0] = decode_one(fl[0], turns, planned_steps);
    else decode_batch(fl, turns, why, planned_steps);
    last_decode_out_s_ = now_s();
    deadline_.pending = false;
    deadline_.oldest_enqueue_s = 0.0;
    ++deadline_.generation;
    weave_until_ = 0;
    // the interleave: a run that a new request cut short is not the run after a chunk (weave.h): the next is
    if (owner_.active || !io_.submit_waiting() || grace_until_ > 0) ws_.ran();
    std::vector<Flight> paused;
    for (size_t k = 0; k < fl.size(); ++k) {
      fl[k].t_paused = now_s();
      if (why[k] == kPaused) paused.push_back(std::move(fl[k]));
      else if (why[k] == kTurn) rot_.push_back(std::move(fl[k]));
      else finish(fl[k], why[k]);
    }
    for (auto it = paused.rbegin(); it != paused.rend(); ++it) rot_.push_front(std::move(*it));
    return true;
  }

  // Session S's history for a run that feeds the flight's next token at pos: the positions before it (one
  // more, the token's own, when a run before fed it: it goes in again, with the same KV).
  void rejoin(Session& S, int pos, uint64_t req) {
    if ((int)S.hist.size() < pos)
      die("serve: req %llu: its session holds %zu positions, its next token goes at %d", (unsigned long long)req,
          S.hist.size(), pos);
    S.hist.resize(pos);
  }

  // Flight f's run alone, in its slot: the decode loop (speculative with drafts, unless --no-spec) from its
  // next token on. Its end (fe::k*), or kPaused / kTurn.
  uint32_t decode_one(Flight& f, bool turns, int planned_steps = 0) {
    const fe::SubmitHeader& h = f.rq.h;
    Session* S = find(h.session_id);
    const int pos = (int)(f.rq.prompt.size() + f.out.size()) - 1, max_new = (int)h.max_new_tokens;
    const int left = max_new - (int)f.out.size();
    rejoin(*S, pos, h.req_id);
    Cmd c{};
    c.op = kCmdDecode;
    c.slot = S->slot;
    c.pos0 = pos;
    c.tokens[0] = f.out.back();
    c.sp = f.sp;
    c.max_new = turns ? std::min(left, weave::turn_left(f.turn, o_.slice)) : left;  // a turn while others wait for a slot
    c.limit = m_.slot_ctx(S->slot);
    const int pos_end_solo = (int)std::min<int64_t>(c.limit, (int64_t)pos + c.max_new);
    int rr = o_.spec ? valid_cont(f, S->slot, pos, pos_end_solo) : 0;
    if (rr > 1 && pf_deadline_on() && (owner_.active || deadline_.pending)) {
      const double dl_ref = deadline_.oldest_enqueue_s > 0.0 ? deadline_.oldest_enqueue_s : last_decode_out_s_;
      if (dl_ref > 0.0) {
        const double elapsed_ms = 1e3 * std::max(0.0, now_s() - dl_ref);
        const double slack_ms = 1e-3 * (double)(pf_target_us() - pf_guard_us()) - elapsed_ms;
        if (slack_ms <= 0.0) {
          rr = 1;
        } else {
          const uint32_t slack_us = (uint32_t)(slack_ms * 1000.0);
          rr = std::min(rr, model::batch_resume_row_cap(1, rr, slack_us));
        }
      }
    }
    if (rr > 1) {
      c.rows = rr;
      std::copy(f.next_tok, f.next_tok + rr, c.tokens);
    } else {
      c.rows = 1;
      c.tokens[0] = f.out.back();
    }
    f.clear_cont();
    c.n_stop = (int)f.rq.stop.size();
    std::copy(f.rq.stop.begin(), f.rq.stop.end(), c.stop);
    c.ahead = 1;
    c.handle = S->h;
    c.snap_every = o_.snap_every;
    c.spec = o_.spec;
    c.max_steps = o_.spec ? planned_steps : 0;
    c.spec_drafts = o_.spec_drafts;
    c.spec_thresh = o_.spec_thresh;
    std::copy(o_.spec_cost, o_.spec_cost + 3, c.spec_cost);
    c.spec_gate = o_.spec_gate;
    std::copy(o_.spec_row_ms, o_.spec_row_ms + model::ops::kDrafts + 1, c.spec_row_ms);
    c.spec_tok = f.spec_tok, c.spec_ms = f.spec_ms;  // the drafts' rate goes on from the last run
    const double t_dec = now_s();
    issue(c);
    std::vector<int32_t> samples;
    uint32_t ctl = 0;
    bool cancel = false, pause = false, woven = false;
    const bool use_burst = tokens_burst_on() && !(f.rq.h.flags & fe::kFlagLogprobs);
    std::vector<int32_t> burst;
    if (use_burst) burst.reserve(model::ops::kSessTok);
    auto flush_burst = [&] {
      if (!burst.empty()) {
        tokens_burst(f.rq, burst.data(), (int)burst.size());
        f.last_token_enqueue_s = now_s();
        burst.clear();
      }
    };
    const DecodeEnd e = decode_loop(m_, c, wd_, [&](int, const model::SampleOut& o, int row) {
      samples.push_back(o.row[row].token);
      if (f.tu.dec1_ms < 0) f.tu.dec1_ms = 1e3 * (now_s() - t_dec);
      if (cancel) return;
      if (Io::cancelled(f.rq)) {
        if (!(ctl & kCtlCancel)) m_.set_ctl(ctl |= kCtlCancel);  // every rank stops after the step that reads it
        cancel = true;
        return;
      }
      if (use_burst) burst.push_back(o.row[row].token);
      else {
        tokens(f.rq, o, row);  // a paused request's last tokens too: the session holds them
        f.last_token_enqueue_s = now_s();
      }
      f.out.push_back(o.row[row].token);
      const bool grace_over = grace_until_ <= 0 || now_s() >= grace_until_;
      if (!(ctl & kCtlPause) && grace_over && pending_admission() && admissible()) {  // a new request: this one pauses for its prefill
        m_.set_ctl(ctl |= kCtlPause);
        pause = true;
      } else if (!(ctl & kCtlPause) && c.max_steps <= 0 && due()) {  // fallback wall-clock interleave pause
        m_.set_ctl(ctl |= kCtlPause);
        pause = woven = true;
      }
    }, use_burst ? OnStepFlush(flush_burst) : OnStepFlush());
    flush_burst();
    if (ctl) m_.set_ctl(0);
    const double dec_dt = now_s() - t_dec;
    f.dec_s += dec_dt;
    if (e.vsteps > 0 && dec_dt > 0) update_weave_step_ms(1, 1e3 * dec_dt / e.vsteps);
    f.decoded += e.sampled;
    f.spec_tok = e.spec_tok, f.spec_ms = e.spec_ms;
    add(f.de, e);
    ++f.slices;
    S->w = std::max(S->w, e.written);
    if (e.fed > 0 && e.why != kEndNumerical) {  // the history: the token it started from, and the samples fed after it
      S->hist.push_back(c.tokens[0]);
      S->hist.insert(S->hist.end(), samples.begin(), samples.begin() + std::max(0, e.fed - 1));
    }
    // a pause's last token may be a stop id (the control word ends the loop before it checks them)
    const bool planned_pause = e.why == kEndPause && !pause;
    if (planned_pause) pause = woven = true;
    const uint32_t why = e.why == kEndNumerical                              ? fe::kError
                         : cancel || e.why == kEndCancel                     ? fe::kCancelled
                         : e.why == kEndStop || (!f.out.empty() && stop_id(f, f.out.back())) ? fe::kStop
                         : e.why == kEndContext                              ? fe::kContext
                         : (int)f.out.size() >= max_new                      ? fe::kLength
                         : pause || e.why == kEndPause                       ? kPaused
                                                                             : kTurn;
    const uint32_t res_why = turn_end(f, turns, woven, e.sampled, why);
    if (res_why == kPaused && e.why == kEndPause && e.next_rows > 1) {
      const int npos = (int)(f.rq.prompt.size() + f.out.size()) - 1;
      if (e.next_pos0 == npos && !f.out.empty() && e.next_tok[0] == f.out.back()) {
        f.next_slot = S->slot;
        f.next_rows = e.next_rows;
        f.next_pos0 = e.next_pos0;
        std::copy(e.next_tok, e.next_tok + e.next_rows, f.next_tok);
      }
    }
    return res_why;
  }

  // The flights' run together, each in its own slot: a row of each per step (batch_loop), or with drafts
  // (spec_batch_loop, B3) when the server has them and the batch is small enough for a draft each; with
  // drafts the last one left pauses, to go on alone. Each one's end (fe::k*), or kPaused / kTurn, in why.
  void decode_batch(std::vector<Flight>& fl, bool turns, std::vector<uint32_t>& why, int planned_steps = 0) {
    const int n = (int)fl.size();
    const bool drafts = o_.spec && m_.spec() && n <= m_.spec_batch_rows() / 2 && n <= m_.spec_batch_entries();
    std::vector<BatchEntry> e(n);
    std::vector<Session*> S(n);
    std::vector<int> rr(n, 1);
    int tot_rr = 0;
    for (int k = 0; k < n; ++k) {
      Flight& f = fl[k];
      S[k] = find(f.rq.h.session_id);
      const int pos = (int)(f.rq.prompt.size() + f.out.size()) - 1;
      rejoin(*S[k], pos, f.rq.h.req_id);
      BatchEntry& x = e[k];
      x.slot = S[k]->slot, x.handle = S[k]->h, x.pos0 = pos, x.token = f.out.back();
      const int left = (int)f.rq.h.max_new_tokens - (int)f.out.size();
      x.max_new = turns ? std::min(left, weave::turn_left(f.turn, o_.slice)) : left;  // a turn while others wait for a slot
      x.limit = m_.slot_ctx(S[k]->slot), x.snap_every = o_.snap_every;
      x.n_stop = (int)f.rq.stop.size();
      std::copy(f.rq.stop.begin(), f.rq.stop.end(), x.stop);
      x.sp = f.sp;
      x.spec_tok = f.spec_tok, x.spec_ms = f.spec_ms;  // the drafts' rate goes on from the last run
      const int pos_end_k = (int)std::min<int64_t>(x.limit, (int64_t)pos + x.max_new);
      const int vc = drafts ? valid_cont(f, S[k]->slot, pos, pos_end_k) : 0;
      rr[k] = vc > 1 ? vc : 1;
      tot_rr += rr[k];
    }
    if (drafts) {
      static const int wide_s = getenv("DSGB10_WIDE_S") ? atoi(getenv("DSGB10_WIDE_S")) : 6;
      static const bool alloc_v7 = !getenv("DSGB10_BATCH_ALLOC_V7") || atoi(getenv("DSGB10_BATCH_ALLOC_V7")) != 0;
      int rows_cap = n >= wide_s ? m_.spec_batch_rows() : model::kDecodeRows;
      if (alloc_v7 && n >= 2) {
        uint32_t cap_us = model::batch_max_step_us(n);
        const bool use_dl = pf_deadline_on() && deadline_.pending;
        const double dl_ref = use_dl ? (deadline_.oldest_enqueue_s > 0.0 ? deadline_.oldest_enqueue_s : last_decode_out_s_)
                                     : (owner_.active ? last_decode_out_s_ : 0.0);
        if ((owner_.active || use_dl) && dl_ref > 0.0) {
          const double elapsed_ms = 1e3 * std::max(0.0, now_s() - dl_ref);
          const double slack_ms = 1e-3 * (double)(pf_target_us() - pf_guard_us()) - elapsed_ms;
          if (slack_ms <= 0.0) {
            rows_cap = n;  // explicit mandatory R = S (0 would disable batch_resume_row_cap)
            cap_us = 0;
          } else {
            const uint32_t slack_us = (uint32_t)(slack_ms * 1000.0);
            cap_us = cap_us > 0 ? std::min(cap_us, slack_us) : slack_us;
          }
        }
        if (cap_us > 0) rows_cap = model::batch_resume_row_cap(n, rows_cap, cap_us);
      }
      while (tot_rr > rows_cap) {
        int best = -1;
        for (int k = 0; k < n; ++k)
          if (rr[k] > 1 && (best < 0 || rr[k] >= rr[best])) best = k;
        if (best < 0) break;
        --rr[best];
        --tot_rr;
      }
      for (int k = 0; k < n; ++k) {
        if (rr[k] > 1) {
          e[k].resume_rows = rr[k];
          std::copy(fl[k].next_tok, fl[k].next_tok + rr[k], e[k].resume_tokens);
        }
        fl[k].clear_cont();
      }
    } else {
      for (int k = 0; k < n; ++k) fl[k].clear_cont();
    }
    Cmd c{};
    c.op = drafts ? kCmdSpecBatch : kCmdBatch;
    c.n = n;
    c.slot = e[0].slot;
    c.flags = o_.spec ? kBatchSolo : 0;
    c.max_steps = drafts ? planned_steps : 0;
    if (drafts) {
      c.spec = 1;
      c.spec_drafts = o_.spec_drafts;
      c.spec_thresh = o_.spec_thresh;
      std::copy(o_.spec_cost, o_.spec_cost + 3, c.spec_cost);
      c.spec_gate = o_.spec_gate;
      std::copy(o_.spec_row_ms, o_.spec_row_ms + model::ops::kDrafts + 1, c.spec_row_ms);
    }
    const double t_dec = now_s();
    issue(c);
    bcast_payload(ring_, e.data(), e.size() * sizeof(BatchEntry), 0);
    uint32_t ctl = 0;
    bool woven = false;  // the interleave paused the batch, not an arrival
    std::vector<std::vector<int32_t>> samples(n);
    std::vector<char> cancel(n, 0);
    // DSGB10_END_EARLY: the requests of this run whose DONE went out already (ended or cancelled). Their sessions stay
    // in flight until the run returns, so a request that arrives pauses the run for them as it does for a free slot.
    const bool early = end_early();
    const bool burst_on = tokens_burst_on();
    std::vector<std::vector<int32_t>> bursts(n);
    auto flush_k = [&](int k) {
      if (!bursts[k].empty()) {
        tokens_burst(fl[k].rq, bursts[k].data(), (int)bursts[k].size());
        fl[k].last_token_enqueue_s = now_s();
        bursts[k].clear();
      }
    };
    int gone = 0;
    auto end_now = [&](int k, Flight& f, uint32_t reason) {
      flush_k(k);  // always enqueue Tokens before Done
      done(f.rq, reason, (uint32_t)f.q, (uint32_t)f.out.size(), f.t_start, f.t_first);
      f.t_done = now_s(), f.why_done = reason;
      ++gone;
    };
    const OnBatch cb = [&](int k, const model::SampleOut& o, int row) {
      Flight& f = fl[k];
      samples[k].push_back(o.row[row].token);
      if (f.tu.dec1_ms < 0) f.tu.dec1_ms = 1e3 * (now_s() - t_dec);
      if (cancel[k]) return;
      if (Io::cancelled(f.rq)) {  // its slot's bit: it ends after the step that reads it
        cancel[k] = 1;
        if (m_.kv_blocks() && !wait_.empty()) ctl |= kCtlPause;
        m_.set_ctl(ctl |= 1u << e[k].slot);
        if (early && f.t_done <= 0) end_now(k, f, fe::kCancelled);  // its tokens stop here; the run's end says cancelled too
        return;
      }
      if (f.t_done > 0) return;  // never: an ended request has no further token
      const int32_t t = o.row[row].token;
      if (burst_on && drafts && !(f.rq.h.flags & fe::kFlagLogprobs)) bursts[k].push_back(t);
      else {
        tokens(f.rq, o, row);  // a paused request's last tokens too: the session holds them
        f.last_token_enqueue_s = now_s();
      }
      f.out.push_back(t);
      // a new request pauses the batch when it can have a slot; one waiting for a slot does when this one
      // ends, which frees one (its session no longer in flight)
      const bool ends = stop_id(f, t) || (int)f.out.size() >= (int)f.rq.h.max_new_tokens;
      if (early && ends) end_now(k, f, stop_id(f, t) ? fe::kStop : fe::kLength);  // the reasons the run's end gives it
      const bool grace_over = grace_until_ <= 0 || now_s() >= grace_until_;
      // The ending flight still owns its reservation until the batch returns.
      const bool released = ends && m_.kv_blocks() && !wait_.empty();
      if (!(ctl & kCtlPause) && (released || (grace_over && pending_admission() && (ends || gone > 0 || admissible())))) {
        m_.set_ctl(ctl |= kCtlPause);
      } else if (!(ctl & kCtlPause) && c.max_steps <= 0 && due()) {  // fallback wall-clock interleave pause
        m_.set_ctl(ctl |= kCtlPause);
        woven = true;
      }
    };
    std::vector<BatchEnd> end(n);
    std::vector<DecodeEnd> dend;
    SpecBatchStats st;
    if (drafts) {
      dend = spec_batch_loop(m_, c, e, wd_, cb, &st, nullptr, 0, burst_on ? OnBatchFlush(flush_k) : OnBatchFlush());
      for (int k = 0; k < n; ++k) flush_k(k);
      for (int k = 0; k < n; ++k) end[k].sampled = dend[k].sampled, end[k].fed = dend[k].fed, end[k].why = dend[k].why;
    } else {
      end = batch_loop(m_, c, e, wd_, cb);
    }
    if (ctl) m_.set_ctl(0);
    const double dt = now_s() - t_dec;
    std::string ends;
    for (int k = 0; k < n; ++k) {
      Flight& f = fl[k];
      const BatchEnd& x = end[k];
      f.dec_s += dt;
      f.decoded += x.sampled, f.batched += x.sampled;
      ++f.slices;
      if (drafts) {
        f.spec_tok = dend[k].spec_tok, f.spec_ms = dend[k].spec_ms;
        add(f.de, dend[k]);
        S[k]->w = std::max(S[k]->w, dend[k].written);
      } else {
        S[k]->w = std::max(S[k]->w, e[k].pos0 + x.fed);
      }
      if (x.fed > 0 && x.why != kEndNumerical) {  // the history: the token it started from, and the samples fed after it
        S[k]->hist.push_back(e[k].token);
        S[k]->hist.insert(S[k]->hist.end(), samples[k].begin(), samples[k].begin() + std::max(0, x.fed - 1));
      }
      const int max_new = (int)f.rq.h.max_new_tokens;
      why[k] = x.why == kEndNumerical                                          ? fe::kError
               : cancel[k] || x.why == kEndCancel                              ? fe::kCancelled
               : x.why == kEndStop || (!f.out.empty() && stop_id(f, f.out.back())) ? fe::kStop
               : x.why == kEndContext                                          ? fe::kContext
               : (int)f.out.size() >= max_new                                  ? fe::kLength
               : x.why == kEndPause                                            ? kPaused
                                                                               : kTurn;
      why[k] = turn_end(f, turns, woven, x.sampled, why[k]);
      if (drafts && why[k] == kPaused && dend[k].why == kEndPause && dend[k].next_rows > 1) {
        const int npos = (int)(f.rq.prompt.size() + f.out.size()) - 1;
        if (dend[k].next_pos0 == npos && !f.out.empty() && dend[k].next_tok[0] == f.out.back()) {
          f.next_slot = S[k]->slot;
          f.next_rows = dend[k].next_rows;
          f.next_pos0 = dend[k].next_pos0;
          std::copy(dend[k].next_tok, dend[k].next_tok + dend[k].next_rows, f.next_tok);
        }
      }
      if (f.t_done > 0 && why[k] != f.why_done) {  // never: its DONE went out with the reason the run's end gives
        std::printf("serve: req %llu: DONE went out early with reason %u, the run ended it with %u\n",
                    (unsigned long long)f.rq.h.req_id, f.why_done, why[k]);
        why[k] = f.why_done;
      }
      char b[64];
      std::snprintf(b, sizeof b, "%s%llu %d %s", k ? ", " : "", (unsigned long long)f.rq.h.req_id, x.sampled,
                    why[k] == kPaused ? "paused" : why[k] == kTurn ? "turn" : why[k] == fe::kStop ? "stop"
                    : why[k] == fe::kLength ? "length" : why[k] == fe::kCancelled ? "cancelled" : "context");
      ends += b;
    }
    // the run for the log: its steps' median (g_t_wait: when each step's samples came); with drafts, the
    // tokens and rows per step, the drafts accepted of those verified, and the steps' GPU ms by rows
    std::vector<double> d;
    for (size_t i = 1; i < g_t_wait.size(); ++i) d.push_back(1e3 * (g_t_wait[i] - g_t_wait[i - 1]));
    std::sort(d.begin(), d.end());
    if (!d.empty()) update_weave_step_ms(std::min(n, 16), d[d.size() / 2]);
    else if (!g_t_wait.empty()) update_weave_step_ms_first(std::min(n, 16), 1e3 * (g_t_wait[0] - t_dec));
    std::string dr;
    if (drafts) {
      int ver = 0, acc = 0;
      for (int k = 0; k < n; ++k) ver += dend[k].verified, acc += dend[k].accepted;
      char b[160];
      std::snprintf(b, sizeof b, "; drafts: %.2f tokens and %.2f rows per step, %d of %d drafts accepted; GPU ms by rows:",
                    st.steps ? (double)st.emitted / st.steps : 0.0, st.steps ? (double)st.rows / st.steps : 0.0, acc, ver);
      dr = b;
      for (int r = 1; r <= model::kMaxRows; ++r)
        if (st.gpu_n[r]) {
          std::snprintf(b, sizeof b, " %d: %.2f (%d)", r, st.gpu_ms[r] / st.gpu_n[r], st.gpu_n[r]);
          dr += b;
        }
      if (st.pause_drained || st.pause_discarded || st.kv_retire) {
        std::snprintf(b, sizeof b, "; pause drained=%d discarded=%d kv_retire=%d",
                      st.pause_drained, st.pause_discarded, st.kv_retire);
        dr += b;
      }
    }
    std::printf("serve: batch of %d: %zu steps in %.1f ms, %.2f ms a step (median); req, tokens, end: %s%s\n", n,
                g_t_wait.size(), 1e3 * dt, d.empty() ? 0.0 : d[d.size() / 2], ends.c_str(), dr.c_str());
  }

  // Paused requests that their client cancelled, or that the server's stop ends, end now, not at their
  // turn; so do requests waiting for a slot, and reads in progress (not at their next chunk).
  void sweep() {
    for (auto it = reads_.begin(); it != reads_.end();) {
      const auto cur = it++;
      if (owner_.active && cur->serial == owner_.serial) {
        if (Io::cancelled(cur->f.rq)) owner_.cancelled = true;
        continue;  // finish-on-cancel: hold read & live slot until started logical piece completes
      }
      if (Io::cancelled(cur->f.rq)) settle(cur);
    }
    for (auto it = wait_.begin(); it != wait_.end();) {
      if (!Io::cancelled(*it)) {
        ++it;
        continue;
      }
      done(*it, fe::kCancelled, 0, 0, now_s(), 0);
      Io::forget(*it);
      it = wait_.erase(it);
    }
    for (size_t i = 0; i < rot_.size();) {
      if (!Io::cancelled(rot_[i].rq)) {
        ++i;
        continue;
      }
      Flight f = std::move(rot_[i]);
      rot_.erase(rot_.begin() + (std::ptrdiff_t)i);
      f.paused_s += now_s() - f.t_paused;
      finish(f, fe::kCancelled);
    }
  }

  // DONE, then the session kept (its snapshots thinned) or freed, and the store held to its budget; the
  // requests held for the session go on.
  void finish(Flight& f, uint32_t why) {
    const fe::SubmitHeader& h = f.rq.h;
    const std::string err = why == fe::kError ? "numerical_corruption: invalid numerical state detected" : "";
    if (f.t_done <= 0) done(f.rq, why, (uint32_t)f.q, (uint32_t)f.out.size(), f.t_start, f.t_first, err);
    Io::forget(f.rq);
    const double t_end = f.t_done > 0 ? f.t_done : now_s();  // DSGB10_END_EARLY: its DONE went out inside its run
    flying_.erase(h.session_id);
    const bool released = later_.erase(h.session_id) > 0;  // the front-end let it go meanwhile
    forget_evicted();
    Session* S = (h.flags & fe::kFlagKeep) && !released && why != fe::kError ? find(h.session_id) : nullptr;
    if (S) thin(*S);
    const model::Model::StateInfo si = S ? m_.state_info(S->h) : model::Model::StateInfo{};
    const DecodeEnd* de = &f.de;
    if (de->vsteps) {
      char h67[48] = "";  // blk7: only with longer blocks, so the default log line is the old one
      if (dspark::draft_rows() > dspark::kDraftModel || dspark::draft_rows_batch() > dspark::kDraftModel)
        std::snprintf(h67, sizeof h67, " 6..7: %d %d;", de->rows_hist[6], de->rows_hist[7]);
      std::printf("serve: req %llu drafts: %d verify steps, %.2f drafts verified and %.2f accepted per step, "
                  "steps verifying 0..5: %d %d %d %d %d %d;%s gate %.3f (%.3f-%.3f); GPU ms by rows:",
                  (unsigned long long)h.req_id, de->vsteps, (double)de->verified / de->vsteps,
                  (double)de->accepted / de->vsteps, de->rows_hist[0], de->rows_hist[1], de->rows_hist[2],
                  de->rows_hist[3], de->rows_hist[4], de->rows_hist[5], h67,
                  de->gate_sum / std::max(1, de->gate_n),
                  de->gate_min, de->gate_max);
      for (int r = 1; r <= model::ops::kDrafts + 1; ++r)
        if (de->gpu_n[r]) std::printf(" %d: %.2f (%d)", r, de->gpu_ms[r] / de->gpu_n[r], de->gpu_n[r]);
      std::printf("\n");
    }
    // the decode's time: from the first token to the end, less the time paused and resuming
    const double t_dec = f.t_first > 0 ? std::max(0.0, t_end - f.t_first - f.paused_s - f.resume_s) : 0;
    char sl[224] = "";  // (a request waits a moment in the turns between its first token and its decode)
    if (f.slices > 1 || f.paused_s >= 0.005 || f.batched)
      std::snprintf(sl, sizeof sl, "; %d slices, paused %.2f s, resumes %.1f ms, %d tokens in batches", f.slices,
                    f.paused_s, 1e3 * f.resume_s, f.batched);
    if (f.t_done > 0) {
      const size_t at = std::strlen(sl);
      std::snprintf(sl + at, sizeof sl - at, "; done sent %.1f ms before its run returned", 1e3 * (now_s() - f.t_done));
    }
    std::printf("serve: req %llu session %016llx: prompt %u, reused %d (%s), prefill %.1f ms (%.0f tok/s), %zu tokens "
                "in %.1f ms (%.1f tok/s), %s; store %.1f MiB; session %d positions, %.1f MiB, %zu window snapshots%s\n",
                (unsigned long long)h.req_id, (unsigned long long)h.session_id, h.n_prompt, f.q, kHow[f.pl.how],
                1e3 * (f.t_first > 0 ? f.t_first - f.t_start : 0.0),
                (h.n_prompt - f.q) / std::max(1e-9, f.t_first - f.t_start), f.out.size(), 1e3 * t_dec,
                f.decoded / std::max(1e-9, t_dec),
                why == fe::kStop ? "stop" : why == fe::kLength ? "length" : why == fe::kCancelled ? "cancelled" : "context",
                m_.state_bytes() / 1048576.0, S ? (int)S->hist.size() : 0, si.bytes / 1048576.0, si.snaps.size(), sl);
    const Turn& u = f.tu;
    std::printf("serve: req %llu turn: state ops %.1f ms (GPU %.1f), %d chunks: layers 0-19 %.1f ms, replay %.1f ms, "
                "head %.1f ms, draft windows %.1f ms, rows %.1f ms; first token to decode %.1f ms, first decode step "
                "%.1f ms\n",
                (unsigned long long)h.req_id, u.ops_ms, u.ops_gpu_ms, u.chunks, u.pf[0], u.pf[1], u.pf[2], u.pf[3],
                u.rows_ms, u.tail_ms, u.dec1_ms);
    if (!S) release(h.session_id);
    for (auto it = held_.begin(); it != held_.end();)  // the session's held requests go on, in order
      if (it->h.session_id == h.session_id) {
        auto& queue = m_.kv_blocks() && !wait_.empty() ? wait_ : ready_;
        queue.push_back(std::move(*it));
        it = held_.erase(it);
      }
      else ++it;
    evict(h.session_id);
  }

  Session* find(uint64_t id) {
    const auto it = sess_.find(id);
    return it == sess_.end() ? nullptr : &it->second;
  }

  model::Model& m_;
  comm::Ring& ring_;
  Watchdog& wd_;
  const ServeOptions& o_;
  Io& io_;
  const size_t budget_;  // the store's bytes kept between requests (the rest: room for the next one)
  std::map<uint64_t, Session> sess_;
  std::vector<uint64_t> slot_;  // the session whose working state each slot holds (0: none)
  std::deque<Flight> rot_;      // requests between their first token and their end, in turn
  double rot_wait_log_ = 0;     // the last "wait in the rotation" log (unix_now), once per 10 s
  std::list<Read> reads_;       // prompt reads in progress, the oldest first (their sessions are in flight)
  Read* mark_read_ = nullptr;   // the read whose state operations the model's marks time (Model::mark)
  weave::Sched ws_;             // whose chunk is next, and when the requests decoding have a run
  void update_weave_step_ms(int bs, double ms) {
    if (bs < 1 || bs > 16 || !(ms > 0.0)) return;
    const double clamped = std::clamp(ms, 15.0, 90.0);
    weave_step_ms_[bs] = weave_step_ms_[bs] > 0.0 ? 0.35 * clamped + 0.65 * weave_step_ms_[bs] : clamped;
  }
  void update_weave_step_ms_first(int bs, double ms) {
    if (bs < 1 || bs > 16 || !(ms > 0.0)) return;
    const double clamped = std::clamp(ms, 15.0, 120.0);
    weave_step_ms_first_[bs] =
        weave_step_ms_first_[bs] > 0.0 ? 0.35 * clamped + 0.65 * weave_step_ms_first_[bs] : clamped;
  }

  double weave_until_ = 0;      // the interleave pauses the run in progress at this time (0: no pause)
  double grace_until_ = 0;      // brief decode grace window after a whole() admission while arrivals queue
  double weave_step_ms_[17] = {};        // measured EMA consecutive-step duration (ms) by active batch size 1..16
  double weave_step_ms_first_[17] = {};  // measured EMA 1-step (launch->wait) duration (ms) by active batch size 1..16
  bool yield_decode_ = false;   // true after a whole() prefill so active decoders run before the next admission
  struct DecodeDeadline {
    bool pending = false;
    double oldest_enqueue_s = 0.0;
    uint64_t generation = 0;
  };
  DecodeDeadline deadline_{};
  struct SliceOwner {
    bool active = false;
    uint64_t serial = 0;
    bool replay = false;
    bool ced = false;
    bool split_replay = false;
    bool pc_last = false;
    bool pc_fresh = false;
    bool pc_more = false;
    int pos = 0;
    int rows = 0;
    int next_rows = 0;
    int next_layer = 0;
    int end_layer = 0;
    int n_snaps = 0;
    int32_t snaps[kMaxSnaps] = {};
    weave::Last pf_after{};
    bool cancelled = false;
  };
  SliceOwner owner_{};
  double last_decode_out_s_ = 0.0;
  uint64_t pending_replay_serial_ = 0;  // serial of read awaiting standalone CED replay phase
  std::deque<Request> held_, ready_, wait_;  // submits for a session in flight; those let go when it ended;
                                             // those waiting for a slot
  std::set<uint64_t> flying_, later_;  // the sessions in flight; RELEASEs of them, applied at their end
  int next_h_ = 1;
  uint64_t clock_ = 0;
  std::mt19937_64 rng_{std::random_device{}()};
};

}  // namespace

int serve(model::Model& m, comm::Ring& ring, Watchdog& wd, const ServeOptions& o) {
  if (o.prefill_rows / o.snap_every > kMaxSnaps) die("serve: more than %d snapshots per prefill chunk", kMaxSnaps);
  if (o.prefill_rows < kReplay) die("serve: prefill chunks of %d rows, fewer than CED's replay", o.prefill_rows);
  signal(SIGPIPE, SIG_IGN);
  signal(SIGINT, on_signal);
  signal(SIGTERM, on_signal);
  fe::HelloEngine hi{};
  hi.version = fe::kVersion;
  hi.max_context = (uint32_t)o.max_ctx;
  hi.vocab_size = model::kVocab;
  hi.eos_id = 1;
  // between requests the store keeps at most its pool less room for one long request (a 64k-position
  // one holds ~0.25 GiB); a request that needs more evicts in the store (model.h state_reserve)
  const size_t cap = std::min(o.budget, m.state_capacity()), room = std::max<size_t>(256ull << 20, cap / 16);
  const size_t budget = cap > room ? cap - room : 0;
  hi.max_sessions = (uint32_t)std::max<size_t>(1, budget / (64ull << 20));
  hi.name_len = (uint32_t)o.name.size();
  Io io(o.socket, Frame(fe::kHelloEngine).add(&hi).add(o.name.data(), o.name.size()).take());
  std::printf("serve: listening on %s (context %d, session store %.2f GiB, kept between requests %.2f GiB)\n",
              o.socket.c_str(), o.max_ctx, m.state_capacity() / 1073741824.0, budget / 1073741824.0);
  end_early();  // its line in the start log
  if (o.weave_ms > 0 && o.ced)
    std::printf("serve: prefill interleave: reads run in chunks (%d rows idle, %d rows while decoding), "
                "%d ms of decode steps after each\n",
                o.prefill_rows, o.weave_rows > 0 ? std::min(o.weave_rows, o.prefill_rows) : o.prefill_rows,
                o.weave_ms);
  Server s(m, ring, wd, o, io, budget);
  s.load_kept();
  s.loop();
  if (g_prof) CUDA_CHECK(cudaProfilerStop());
  std::printf("serve: stopped\n");
  return 0;
}

}  // namespace srv
