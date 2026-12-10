// Exactness of libvship on a real pair of videos: every frame's SSIMULACRA2, Butteraugli and CVVDP (the last two with
// and without their distortion map) as exact hex floats and hashes of the maps, so that the outputs of two builds can
// be compared line by line.
// usage: frameidentity ref.mkv dist.mkv frames plain|pinned|pad|grow [start seconds] [gpu]
// FFmpeg decodes the videos into a pipe, each at its own bit depth: 10-bit 4:2:0 if it is 10-bit, else 8-bit 4:2:0,
// scored as BT.709 limited range. The frames are handed over
//  plain: from ordinary memory        pinned: from Vship_PinnedMalloc2's, which the GPU reads itself
//  pad:   with padded lines           grow:   with lines padded more each frame, so that the input's buffers grow
#include "VshipAPI.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// What a command writes, as it is (Windows' pipes change line ends unless told not to)
static FILE* outputOf(const std::string& command) {
#ifdef _WIN32
    return _popen(command.c_str(), "rb");
#else
    return popen(command.c_str(), "r");
#endif
}

static void check(Vship_Exception e, const char* what) {
    if (e == 0) return;
    char msg[1024];
    Vship_GetErrorMessage(e, msg, sizeof msg);
    fprintf(stderr, "%s: %s\n", what, msg);
    exit(1);
}

static uint64_t fnv(const std::vector<float>& map) {
    uint64_t h = 1469598103934665603ull;
    const uint8_t* bytes = (const uint8_t*)map.data();
    for (size_t i = 0; i < map.size() * sizeof(float); i++) { h ^= bytes[i]; h *= 1099511628211ull; }
    return h;
}

// A video's frames as FFmpeg decodes them
struct Video {
    FILE* pipe = nullptr;
    int64_t w = 0, h = 0;
    int bytes = 1; // per sample

    Video(const std::string& file, const std::string& start, int frames) {
        FILE* probe = outputOf("ffprobe -v error -select_streams v:0 -show_entries stream=width,height,pix_fmt -of csv=p=0 \"" + file + "\"");
        long long width = 0, height = 0;
        char pixelFormat[64] = {};
        if (!probe || fscanf(probe, "%lld,%lld,%63[^,\r\n]", &width, &height, pixelFormat) != 3) { fprintf(stderr, "cannot read %s\n", file.c_str()); exit(1); }
        pclose(probe);
        w = width; h = height;
        bytes = strstr(pixelFormat, "10") ? 2 : 1;
        pipe = outputOf("ffmpeg -v error -ss " + start + " -i \"" + file + "\" -frames:v " + std::to_string(frames) + " -f rawvideo -pix_fmt " + (bytes == 2 ? "yuv420p10le" : "yuv420p") + " -");
        if (!pipe) { fprintf(stderr, "cannot start ffmpeg\n"); exit(1); }
    }
    ~Video() { pclose(pipe); }

    Vship_Colorspace_t colorspace() const {
        Vship_Colorspace_t cs{};
        cs.width = w; cs.height = h;
        cs.target_width = -1; cs.target_height = -1;
        cs.sample = bytes == 2 ? Vship_SampleUINT10 : Vship_SampleUINT8;
        cs.range = Vship_RangeLimited;
        cs.subsampling = {1, 1}; cs.chromaLocation = Vship_ChromaLoc_Left;
        cs.YUVMatrix = Vship_MATRIX_BT709; cs.transferFunction = Vship_TRC_BT709; cs.primaries = Vship_PRIMARIES_BT709;
        return cs;
    }
};

// The chroma's width or height, rounded up as FFmpeg and the library do
static int64_t half(int64_t size) { return (size + 1) / 2; }

// One frame's planes, with up to maxPad extra bytes after each line of the luma (half as many for the chroma)
struct Frame {
    uint8_t* base = nullptr;
    bool pinned;
    int gpu;
    int64_t lineSize[3];
    const uint8_t* ptr[3];

    Frame(const Video& v, int64_t maxPad, bool pinned, int gpu) : pinned(pinned), gpu(gpu) {
        const size_t size = (v.w * v.bytes + maxPad) * v.h + 2 * (half(v.w) * v.bytes + maxPad / 2) * half(v.h);
        if (pinned) check(Vship_PinnedMalloc2((void**)&base, size, gpu), "pinned memory");
        else base = new uint8_t[size]();
    }
    ~Frame() {
        if (pinned) check(Vship_PinnedFree2(base, gpu), "pinned memory");
        else delete[] base;
    }
    void read(const Video& v, int64_t pad) {
        uint8_t* plane = base;
        for (int p = 0; p < 3; p++) {
            const int64_t width = (p ? half(v.w) : v.w) * v.bytes, height = p ? half(v.h) : v.h;
            lineSize[p] = width + (p ? pad / 2 : pad);
            ptr[p] = plane;
            for (int64_t y = 0; y < height; y++, plane += lineSize[p])
                if (fread(plane, 1, width, v.pipe) != (size_t)width) { fprintf(stderr, "the video ends too early\n"); exit(1); }
        }
    }
};

int main(int argc, char** argv) {
    const std::string mode = argc > 4 ? argv[4] : "";
    if (mode != "plain" && mode != "pinned" && mode != "pad" && mode != "grow") {
        fprintf(stderr, "usage: frameidentity ref.mkv dist.mkv frames plain|pinned|pad|grow [start seconds] [gpu]\n");
        return 1;
    }
    const int frames = atoi(argv[3]), gpu = argc > 6 ? atoi(argv[6]) : 0;
    const char* start = argc > 5 ? argv[5] : "0";
    const int64_t pad = mode == "pad" || mode == "grow" ? 64 : 0, padStep = mode == "grow" ? 512 : 0;

    Vship_DeviceInfo info{};
    check(Vship_GetDeviceInfo(&info, gpu), "GPU");
    Video ref(argv[1], start, frames), dis(argv[2], start, frames);
    printf("%s, %lldx%lld, %d and %d bytes a sample, %s\n", info.name, (long long)ref.w, (long long)ref.h, ref.bytes, dis.bytes, mode.c_str());

    Vship_InitSSIMULACRA2_1 ssimu2{Vship_StructInitSSIMULACRA2_1, ref.colorspace(), dis.colorspace(), gpu};
    Vship_InitButteraugli_1 butter{Vship_StructInitButteraugli_1, ref.colorspace(), dis.colorspace(), 5, 203.f, gpu};
    Vship_InitCVVDP_1 cvvdp{Vship_StructInitCVVDP_1, ref.colorspace(), dis.colorspace(), 24000.f / 1001.f, false, ref.w > 1920 ? "standard_4k" : "standard_fhd", nullptr, gpu};
    Vship_Handle s, b, bMap, c, cMap;
    check(Vship_InitHandler(&s, &ssimu2), "SSIMULACRA2");
    for (Vship_Handle* handler : {&b, &bMap}) check(Vship_InitHandler(handler, &butter), "Butteraugli");
    for (Vship_Handle* handler : {&c, &cMap}) check(Vship_InitHandler(handler, &cvvdp), "CVVDP");
    int64_t mapWidth = 0, mapHeight = 0;
    check(Vship_GetDistmapResolution(cMap, &mapWidth, &mapHeight), "CVVDP's map");
    std::vector<float> butterMap(ref.w * ref.h), cvvdpMap(mapWidth * mapHeight);
    {
        Frame r(ref, pad + padStep * frames, mode == "pinned", gpu), d(dis, pad + padStep * frames, mode == "pinned", gpu);
        for (int n = 0; n < frames; n++) {
            r.read(ref, pad + padStep * n);
            d.read(dis, pad + padStep * n);
            auto score = [&](Vship_Handle handler, auto result, const char* what) {
                check(Vship_ComputeHandler(handler, &result, r.ptr, d.ptr, r.lineSize, d.lineSize), what);
                return result;
            };
            const auto sScore = score(s, Vship_ScoreSSIMULACRA2{Vship_StructScoreSSIMULACRA2}, "SSIMULACRA2");
            const auto bScore = score(b, Vship_ScoreButteraugli{Vship_StructScoreButteraugli}, "Butteraugli");
            const auto bMapScore = score(bMap, Vship_ScoreButteraugli{Vship_StructScoreButteraugli, 0, 0, 0, (const uint8_t*)butterMap.data(), ref.w * 4}, "Butteraugli's map");
            const auto cScore = score(c, Vship_ScoreCVVDP{Vship_StructScoreCVVDP}, "CVVDP");
            const auto cMapScore = score(cMap, Vship_ScoreCVVDP{Vship_StructScoreCVVDP, 0, (const uint8_t*)cvvdpMap.data(), mapWidth * 4}, "CVVDP's map");
            printf("%d ssimu2 %a | butter %a %a %a | butter+map %a %a %a %016llx | cvvdp %a | cvvdp+map %a %016llx\n", n, sScore.score,
                   bScore.normQ, bScore.norm3, bScore.norminf, bMapScore.normQ, bMapScore.norm3, bMapScore.norminf, (unsigned long long)fnv(butterMap),
                   cScore.score, cMapScore.score, (unsigned long long)fnv(cvvdpMap));
        }
    }
    for (Vship_Handle handler : {s, b, bMap, c, cMap}) check(Vship_FreeHandler(handler), "freeing a scorer");
    return 0;
}
