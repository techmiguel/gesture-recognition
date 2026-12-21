// Host harness around esp32s3_inference/gesture_stream.h, for tools/stream_sim.py
// and tests/test_stream.py. Built with: g++ -std=c++17 -I esp32s3_inference
//
//   stream_harness windows   stdin: one sample per line, 6 values
//                            stdout: one line per window the firmware would
//                            classify: the sample count, then 600 values
//   stream_harness decide    stdin: "<class> <score>" per window; "R" starts a new
//                            stream (fresh decider)
//                            stdout: "<stream> <window> <class> <votes> <windows>
//                            <mean_score>" for every decision; streams count from 0
//                            at each R, windows from 0 in each stream
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "gesture_stream.h"

static const int WINDOW_SIZE = 100, NUM_AXES = 6, NUM_CLASSES = 5, REST = 4;

static int windows() {
    static gr::SampleRing<WINDOW_SIZE, NUM_AXES> ring;
    float v[NUM_AXES];
    uint32_t t = 0;
    while (scanf("%f %f %f %f %f %f", &v[0], &v[1], &v[2], &v[3], &v[4], &v[5]) == 6) {
        ring.push(v, t);
        t += 10000;
        if (!ring.window_due(gr::kHop)) continue;
        printf("%u", (unsigned)ring.count());
        for (int i = 0; i < WINDOW_SIZE; i++)
            for (int j = 0; j < NUM_AXES; j++) printf(" %.9g", ring.at(i)[j]);
        printf("\n");
    }
    return 0;
}

static int decide() {
    gr::GestureDecider<NUM_CLASSES> dec(REST);
    char tok[64];
    int stream = 0, n = 0;
    bool started = false;
    while (scanf("%63s", tok) == 1) {
        if (strcmp(tok, "R") == 0) {
            if (started) stream++;
            started = true;
            dec = gr::GestureDecider<NUM_CLASSES>(REST);
            n = 0;
            continue;
        }
        int cls = atoi(tok);
        float score;
        if (scanf("%f", &score) != 1) return 2;
        gr::Decision d;
        if (dec.step(cls, score, &d))
            printf("%d %d %d %d %d %.6f\n", stream, n, d.cls, d.votes, d.windows, d.mean_score);
        n++;
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc == 2 && strcmp(argv[1], "windows") == 0) return windows();
    if (argc == 2 && strcmp(argv[1], "decide") == 0) return decide();
    fprintf(stderr, "usage: stream_harness windows|decide\n");
    return 2;
}
