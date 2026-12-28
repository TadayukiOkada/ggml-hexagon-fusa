#pragma once

#include "ggml.h"
#include "htp-fusion.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

// 1 enables every fusion. Larger values select only the requested bits.
static int split_fusion_mask() {
    const char * value = std::getenv("GGML_HEXAGON_OPFUSION");
    return value ? std::atoi(value) : 1;
}

static bool split_enabled(int mask, htp_fusion_flags flag) {
    return mask == 1 || (mask > 1 && (mask & flag) != 0);
}

// Plan-only tests have no numerical checks, so they always need the profile events.
// Device tests may explicitly disable profiling while checking the computed tensors.
static bool configure_split_profile(bool plan_only) {
    if (setenv("GGML_HEXAGON_PROFILE", "1", plan_only) != 0) {
        std::perror("GGML_HEXAGON_PROFILE");
        std::exit(EXIT_FAILURE);
    }
    return std::atoi(std::getenv("GGML_HEXAGON_PROFILE")) != 0;
}

struct profile_capture {
    std::mutex lock;
    std::vector<std::string> ops;
    ggml_log_callback prev = nullptr;
    void * prev_data = nullptr;

    void clear() {
        std::lock_guard<std::mutex> guard(lock);
        ops.clear();
    }

    bool has(const char * name) {
        std::lock_guard<std::mutex> guard(lock);
        for (const auto & op : ops) {
            if (op == name) return true;
        }
        return false;
    }

    bool has_unfused(const char * name) {
        std::lock_guard<std::mutex> guard(lock);
        bool found = false;
        for (const auto & op : ops) {
            if (op.find('+') != std::string::npos || op == "MUL_MAT_NX") return false;
            found |= op == name;
        }
        return found;
    }

    std::string summary() {
        std::lock_guard<std::mutex> guard(lock);
        std::string out;
        for (size_t i = 0; i < ops.size(); ++i) {
            if (i) out += ",";
            out += ops[i];
        }
        return out;
    }

    static void callback(ggml_log_level level, const char * text, void * user) {
        auto & cap = *static_cast<profile_capture *>(user);
        if (cap.prev) {
            cap.prev(level, text, cap.prev_data);
        }
        const char * p = std::strstr(text, "profile-op ");
        if (!p) return;
        p += std::strlen("profile-op ");
        const char * bar = std::strchr(p, '|');
        if (!bar) return;
        std::string name(p, (size_t) (bar - p));
        if (name == "OPBATCH") return;
        std::lock_guard<std::mutex> guard(cap.lock);
        cap.ops.push_back(std::move(name));
    }
};
