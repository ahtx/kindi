// Probe: NVMe -> DirectStorage -> shared D3D12 buffer -> HIP.
// Reads real regions of a GGUF with DirectStorage 1.4, verifies the bytes
// through a HIP D2H copy, then measures sustained read bandwidth.
//
// Build (SDK hipcc, from the repo):
//   hipcc --rocm-device-lib-path=<sdk>/lib/llvm/amdgcn/bitcode -std=c++17 -O2 \
//     --offload-arch=gfx1031 -I<ds pkg>/native/include dstorage_hip_probe.cpp \
//     -L<ds pkg>/native/lib/x64 -ldstorage -ld3d12 -ldxgi -o probe.exe
// Run with amdhip64_7.dll, dstorage.dll, dstoragecore.dll beside the exe.
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <dstorage.h>
#include <wrl/client.h>
#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>
#include <fstream>
#include <chrono>

using Microsoft::WRL::ComPtr;

#define CK(x) do { HRESULT hr_ = (x); if (FAILED(hr_)) { \
    std::printf("FAIL %s hr=0x%08lx line %d\n", #x, (unsigned long)hr_, __LINE__); return 1; } } while (0)
#define HK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    std::printf("FAIL %s: %s line %d\n", #x, hipGetErrorString(e_), __LINE__); return 1; } } while (0)

int main(int argc, char** argv) {
    const char* path = argc > 1 ? argv[1]
        : "E:\\DeepSeek-V4-Flash-0731-K160-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-imatrix.gguf";
    const size_t CHUNK = 64ull << 20;     // 64 MiB per request
    const int REPS = 8;

    int nd = 0;
    HK(hipGetDeviceCount(&nd));
    if (nd < 1) { std::printf("no HIP device\n"); return 1; }
    HK(hipSetDevice(0));
    std::printf("hip device 0 ok\n");

    // ---- D3D12 device on the AMD adapter
    ComPtr<IDXGIFactory6> factory;
    CK(CreateDXGIFactory1(IID_PPV_ARGS(&factory)));
    ComPtr<IDXGIAdapter1> adapter, pick;
    DXGI_ADAPTER_DESC1 adesc{};
    for (UINT i = 0; factory->EnumAdapters1(i, &adapter) != DXGI_ERROR_NOT_FOUND; ++i) {
        if (SUCCEEDED(adapter->GetDesc1(&adesc)) && adesc.VendorId == 0x1002) { pick = adapter; break; }
    }
    if (!pick) { std::printf("no AMD adapter\n"); return 1; }
    ComPtr<ID3D12Device> dev;
    CK(D3D12CreateDevice(pick.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&dev)));

    // ---- shared destination buffer, DirectStorage wants COPY_DEST
    D3D12_HEAP_PROPERTIES hp{}; hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC bd{};
    bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    bd.Width = CHUNK; bd.Height = 1; bd.DepthOrArraySize = 1; bd.MipLevels = 1;
    bd.Format = DXGI_FORMAT_UNKNOWN; bd.SampleDesc.Count = 1;
    bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR; bd.Flags = D3D12_RESOURCE_FLAG_NONE;
    ComPtr<ID3D12Resource> buf;
    CK(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_SHARED, &bd,
                                    D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&buf)));

    // ---- DirectStorage queue
    ComPtr<IDStorageFactory> dsf;
    CK(DStorageGetFactory(IID_PPV_ARGS(&dsf)));
    dsf->SetStagingBufferSize(64u << 20);
    DSTORAGE_QUEUE_DESC qd{};
    qd.SourceType = DSTORAGE_REQUEST_SOURCE_FILE;
    qd.Capacity = 128;
    qd.Priority = DSTORAGE_PRIORITY_NORMAL;
    qd.Name = "probe";
    qd.Device = dev.Get();
    ComPtr<IDStorageQueue> queue;
    CK(dsf->CreateQueue(&qd, IID_PPV_ARGS(&queue)));

    std::wstring wpath(path, path + std::strlen(path));
    ComPtr<IDStorageFile> file;
    CK(dsf->OpenFile(wpath.c_str(), IID_PPV_ARGS(&file)));

    ComPtr<ID3D12Fence> fence;
    CK(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)));
    HANDLE ev = CreateEvent(nullptr, FALSE, FALSE, nullptr);

    auto read_chunk = [&](uint64_t off, uint64_t& val) -> HRESULT {
        DSTORAGE_REQUEST req{};
        req.Options.SourceType = DSTORAGE_REQUEST_SOURCE_FILE;
        req.Options.DestinationType = DSTORAGE_REQUEST_DESTINATION_BUFFER;
        req.Options.CompressionFormat = DSTORAGE_COMPRESSION_FORMAT_NONE;
        req.Source.File.Source = file.Get();
        req.Source.File.Offset = off;
        req.Source.File.Size = (UINT32)CHUNK;
        req.Destination.Buffer.Resource = buf.Get();
        req.Destination.Buffer.Offset = 0;
        req.Destination.Buffer.Size = (UINT32)CHUNK;
        req.UncompressedSize = (UINT32)CHUNK;
        queue->EnqueueRequest(&req);
        queue->EnqueueSignal(fence.Get(), ++val);
        queue->Submit();
        if (fence->SetEventOnCompletion(val, ev) != S_OK) return E_FAIL;
        return WaitForSingleObject(ev, 30000) == WAIT_OBJECT_0 ? S_OK : E_FAIL;
    };

    uint64_t val = 0;
    if (read_chunk(0, val) != S_OK) { std::printf("first read failed\n"); return 1; }

    // ---- HIP import and byte verification against the file
    HANDLE sh = nullptr;
    CK(dev->CreateSharedHandle(buf.Get(), nullptr, GENERIC_ALL, nullptr, &sh));
    hipExternalMemoryHandleDesc hd{};
    hd.type = hipExternalMemoryHandleTypeD3D12Resource;
    hd.handle.win32.handle = sh;
    hd.size = CHUNK; hd.flags = 0;
    hipExternalMemory_t ext{};
    HK(hipImportExternalMemory(&ext, &hd));
    void* p = nullptr;
    hipExternalMemoryBufferDesc bdsc{}; bdsc.size = CHUNK;
    HK(hipExternalMemoryGetMappedBuffer(&p, ext, &bdsc));

    std::vector<unsigned char> got(CHUNK), want(CHUNK);
    HK(hipMemcpy(got.data(), p, CHUNK, hipMemcpyDeviceToHost));
    std::ifstream f(path, std::ios::binary);
    f.read((char*)want.data(), CHUNK);
    size_t diff = 0;
    for (size_t i = 0; i < CHUNK; i++) if (got[i] != want[i]) diff++;
    std::printf("bytes: %s (%zu/%zu differ), first %02x %02x %02x %02x\n",
                diff ? "MISMATCH" : "MATCH", diff, (size_t)CHUNK,
                got[0], got[1], got[2], got[3]);

    // ---- throughput: REPS reads at consecutive 64 MiB offsets
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < REPS; i++) {
        if (read_chunk((uint64_t)(i + 1) * CHUNK, val) != S_OK) { std::printf("read %d failed\n", i); return 1; }
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double s = std::chrono::duration<double>(t1 - t0).count();
    std::printf("DirectStorage->D3D12: %.2f GiB in %.3f s = %.2f GB/s\n",
                REPS * (double)CHUNK / (1 << 30), s, REPS * (double)CHUNK / s / 1e9);

    HK(hipDestroyExternalMemory(ext));
    CloseHandle(sh);
    CloseHandle(ev);
    return diff ? 2 : 0;
}
