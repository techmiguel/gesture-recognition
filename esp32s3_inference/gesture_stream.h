// Streaming windowing and gesture decision for esp32s3_inference.ino.
//
// Plain C++ with no Arduino or TFLite dependency, so the host tests compile this
// same file (tests/host/stream_harness.cpp) and run the firmware's exact logic on
// recorded data; see tools/stream_sim.py.
//
// Why: every training window ends wherever the operator pressed the key, with the
// gesture somewhere in its second half. Back-to-back 1 s windows on the device fall
// wherever they fall, so a gesture is usually cut in two. Here the last
// WINDOW_SIZE samples are classified every kHop samples (sliding window), so some
// windows always line up with the gesture as in training, and GestureDecider turns
// the stream of per-window predictions into one decision per gesture.
#pragma once

#include <stdint.h>
#include <string.h>

#ifndef GR_HOP
#define GR_HOP 10            // samples between inferences: 100 ms at 100 Hz
#endif
#ifndef GR_END_QUIET
#define GR_END_QUIET 4       // windows without a gesture vote that close an event
#endif
#ifndef GR_MAX_EVENT
#define GR_MAX_EVENT 30      // windows after which an event is closed anyway (3 s)
#endif

namespace gr {

constexpr int   kHop            = GR_HOP;
constexpr int   kEndQuiet       = GR_END_QUIET;
constexpr int   kMaxEvent       = GR_MAX_EVENT;
constexpr float kVoteThreshold  = 0.90f;   // same as the old CONFIDENCE_THRESHOLD

// Last N samples of AXES values, oldest first. push() overwrites the oldest.
template <int N, int AXES>
class SampleRing {
public:
    void push(const float* v, uint32_t t_us) {
        memcpy(buf_[head_], v, sizeof(buf_[0]));
        t_us_[head_] = t_us;
        head_ = (head_ + 1) % N;
        if (count_ != UINT32_MAX) count_++;
    }
    bool     full()  const { return count_ >= (uint32_t)N; }
    uint32_t count() const { return count_; }   // samples pushed since start
    // i = 0 is the oldest sample in the window, N - 1 the newest (valid once full()).
    const float* at(int i)   const { return buf_[(head_ + i) % N]; }
    uint32_t     t_us(int i) const { return t_us_[(head_ + i) % N]; }
    // A window is due every kHop samples once the ring is full.
    bool window_due(int hop) const { return full() && (count_ - N) % (uint32_t)hop == 0; }

private:
    float    buf_[N][AXES] = {};
    uint32_t t_us_[N]      = {};
    int      head_         = 0;
    uint32_t count_        = 0;
};

struct Decision {
    int   cls;          // winning class
    int   votes;        // windows that voted for it
    int   windows;      // windows in the event, trailing quiet ones included
    float mean_score;   // mean top score of the winning votes
};

// One gesture = one event. A window votes for class c when its top class is a
// gesture (not rest) with score >= kVoteThreshold. The first vote opens an event;
// kEndQuiet windows in a row without a vote close it (or kMaxEvent windows in
// total), and the event is decided for the class with the most votes (ties: the
// higher summed score). Windows that only catch the start or the end of a gesture
// do give confident wrong classes now and then, but in fewer windows than the
// ones aligned with it; tools/stream_sim.py measures this on recorded data.
template <int C>
class GestureDecider {
public:
    explicit GestureDecider(int rest_class) : rest_(rest_class) { reset(); }

    // Feed one window's top class and score. Returns true when an event closes,
    // with the decision in *d.
    bool step(int cls, float score, Decision* d) {
        const bool vote = score >= kVoteThreshold && cls != rest_ && cls >= 0 && cls < C;
        if (vote) {
            if (!active_) { reset(); active_ = true; }
            votes_[cls]++;
            sum_[cls] += score;
            quiet_ = 0;
        } else if (active_) {
            quiet_++;
        }
        if (!active_) return false;
        windows_++;
        if (quiet_ < kEndQuiet && windows_ < kMaxEvent) return false;

        int best = -1;
        for (int c = 0; c < C; c++) {
            if (votes_[c] == 0) continue;
            if (best < 0 || votes_[c] > votes_[best] ||
                (votes_[c] == votes_[best] && sum_[c] > sum_[best])) best = c;
        }
        d->cls        = best;
        d->votes      = votes_[best];
        d->windows    = windows_;
        d->mean_score = sum_[best] / votes_[best];
        reset();
        return true;
    }

    bool active() const { return active_; }

private:
    void reset() {
        active_ = false; quiet_ = 0; windows_ = 0;
        for (int c = 0; c < C; c++) { votes_[c] = 0; sum_[c] = 0.0f; }
    }

    int   rest_;
    bool  active_;
    int   quiet_, windows_;
    int   votes_[C];
    float sum_[C];
};

}  // namespace gr
