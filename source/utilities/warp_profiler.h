#ifndef WARP_PROFILER_H
#define WARP_PROFILER_H

#include <chrono>
#include <cstdlib>
#include <cstdint>
#include <iostream>
#include <iomanip>
#include <string>
#include <unordered_map>
#include <vector>
#include <algorithm>

struct WarpProfiler {
    bool enabled = false;
    uint64_t total_steps = 0;
    uint64_t total_tracks = 0;
    uint64_t field_calls = 0;
    uint64_t field_nonzero = 0;
    uint64_t field_ns = 0;
    uint64_t stepping_ns = 0;
    uint64_t process_hits_calls = 0;
    uint64_t process_hits_ns = 0;
    uint64_t end_of_event_ns = 0;
    uint64_t mothers_ns = 0;
    uint64_t digitize_ns = 0;
    uint64_t write_event_ns = 0;
    uint64_t total_trajectories = 0;
    uint64_t total_traj_points = 0;
    uint64_t n_events = 0;

    std::unordered_map<std::string, uint64_t> steps_by_particle;
    std::unordered_map<std::string, uint64_t> steps_by_solid;
    std::unordered_map<std::string, uint64_t> steps_by_volume;
    std::unordered_map<std::string, uint64_t> steps_by_process;
    std::unordered_map<std::string, uint64_t> steps_by_sd;
    std::unordered_map<std::string, uint64_t> ns_by_sd;
    std::unordered_map<std::string, uint64_t> em_ebins;

    WarpProfiler() {
        const char* env = std::getenv("GEMC_PROFILE");
        enabled = (env != nullptr && env[0] == '1');
    }

    static inline WarpProfiler& instance() {
        static WarpProfiler p;
        return p;
    }

    static inline uint64_t now_ns() {
        return static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count());
    }

    static void print_top(const char* title, const std::unordered_map<std::string, uint64_t>& m,
                          uint64_t denom, int topk = 20, const char* unit = "steps") {
        std::vector<std::pair<std::string, uint64_t>> v(m.begin(), m.end());
        std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
        std::cout << "\n[WARP_PROFILE] " << title << ":\n";
        int shown = 0;
        for (const auto& kv : v) {
            if (shown++ >= topk) break;
            double pct = denom ? (100.0 * kv.second / denom) : 0.0;
            std::cout << "  " << std::left << std::setw(36) << kv.first
                      << std::right << std::setw(12) << kv.second << " " << unit
                      << "  (" << std::fixed << std::setprecision(2) << pct << "%)\n";
        }
    }

    void dump() const {
        if (!enabled) return;
        std::cout << "\n================ WARP STEP/WALL PROFILE ================\n";
        std::cout << "Events profiled:       " << n_events << "\n";
        std::cout << "Total tracks:          " << total_tracks
                  << " (" << (n_events ? (double)total_tracks / n_events : 0.0) << "/ev)\n";
        std::cout << "Total steps:           " << total_steps
                  << " (" << (n_events ? (double)total_steps / n_events : 0.0) << "/ev)\n";
        std::cout << "Total trajectories:    " << total_trajectories
                  << " (" << (n_events ? (double)total_trajectories / n_events : 0.0) << "/ev), "
                  << "traj points: " << total_traj_points
                  << " (" << (n_events ? (double)total_traj_points / n_events : 0.0) << "/ev)\n";
        std::cout << "GetFieldValue calls:   " << field_calls
                  << " (" << (n_events ? (double)field_calls / n_events : 0.0) << "/ev), "
                  << "nonzero: " << field_nonzero
                  << " (" << (field_calls ? 100.0 * field_nonzero / field_calls : 0.0) << "%)\n";
        std::cout << "GetFieldValue time:    " << (field_ns / 1e9) << " s\n";
        std::cout << "ProcessHits calls:     " << process_hits_calls
                  << " (" << (n_events ? (double)process_hits_calls / n_events : 0.0) << "/ev), "
                  << "time: " << (process_hits_ns / 1e9) << " s\n";
        std::cout << "EndOfEventAction time: " << (end_of_event_ns / 1e9) << " s"
                  << " (mothers=" << (mothers_ns / 1e9) << " s, "
                  << "writeEvent=" << (write_event_ns / 1e9) << " s)\n";

        print_top("Steps by Particle", steps_by_particle, total_steps, 15);
        print_top("Steps by Solid Type", steps_by_solid, total_steps, 15);
        print_top("Steps by PostStep Process", steps_by_process, total_steps, 20);
        print_top("Steps by LogicalVolume (Top 30)", steps_by_volume, total_steps, 30);
        print_top("EM (e-/e+/gamma) Steps by Kinetic Energy", em_ebins, total_steps, 10);
        print_top("ProcessHits Calls by SD", steps_by_sd, process_hits_calls, 20, "calls");
        print_top("ProcessHits Time (us) by SD", ns_by_sd, process_hits_ns, 20, "ns");
        std::cout << "========================================================\n" << std::flush;
    }
};

#endif
