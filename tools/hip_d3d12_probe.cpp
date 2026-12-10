// Probe: can a HIP kernel read/write a D3D12 shared buffer on Windows?
// D3D12 default-heap buffer -> CreateSharedHandle -> hipImportExternalMemory
// (D3D12Resource) -> hipExternalMemoryGetMappedBuffer -> HIP kernel writes a
// pattern -> D3D12 readback verifies the bytes.
//
// Build (from the ROCm shell):
//   hipcc -std=c++17 -O2 --offload-arch=gfx1031 hip_d3d12_probe.cpp \
//     -ld3d12 -ldxgi -o hip_d3d12_probe.exe
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdint>
#include <vector>

using Microsoft::WRL::ComPtr;

#define CK(x) do { HRESULT hr_ = (x); if (FAILED(hr_)) { \
    std::printf("FAIL %s hr=0x%08lx line %d\n", #x, (unsigned long)hr_, __LINE__); return 1; } } while (0)
#define HK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    std::printf("FAIL %s: %s line %d\n", #x, hipGetErrorString(e_), __LINE__); return 1; } } while (0)

__global__ void fill_kernel(unsigned char* p, size_t n, unsigned char v) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) p[i] = (unsigned char)(v + (i & 7));
}

int main() {
    const size_t N = 1 << 20;   // 1 MiB

    int nd = 0;
    hipError_t he = hipGetDeviceCount(&nd);
    std::printf("hip devices: %d (%s)\n", nd, hipGetErrorString(he));
    if (nd > 0) {
        hipDeviceProp_t prop{};
        hipGetDeviceProperties(&prop, 0);
        std::printf("hip dev0: %s\n", prop.name);
        HK(hipSetDevice(0));
    }

    // ---- D3D12 device (the AMD adapter)
    ComPtr<IDXGIFactory6> factory;
    CK(CreateDXGIFactory1(IID_PPV_ARGS(&factory)));
    ComPtr<IDXGIAdapter1> adapter, pick;
    DXGI_ADAPTER_DESC1 desc{};
    for (UINT i = 0; factory->EnumAdapters1(i, &adapter) != DXGI_ERROR_NOT_FOUND; ++i) {
        if (SUCCEEDED(adapter->GetDesc1(&desc)) && desc.VendorId == 0x1002) { pick = adapter; break; }
    }
    if (!pick) { std::printf("no AMD D3D12 adapter\n"); return 1; }
    std::wprintf(L"adapter: %s\n", desc.Description);

    ComPtr<ID3D12Device> dev;
    CK(D3D12CreateDevice(pick.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&dev)));

    D3D12_HEAP_PROPERTIES hp{}; hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC bd{};
    bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    bd.Width = N; bd.Height = 1; bd.DepthOrArraySize = 1; bd.MipLevels = 1;
    bd.Format = DXGI_FORMAT_UNKNOWN; bd.SampleDesc.Count = 1;
    bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    bd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    ComPtr<ID3D12Resource> buf;
    CK(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_SHARED, &bd,
                                    D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&buf)));

    // ---- export and import into HIP
    HANDLE h = nullptr;
    CK(dev->CreateSharedHandle(buf.Get(), nullptr, GENERIC_ALL, nullptr, &h));
    std::printf("shared handle %p\n", h);

    hipExternalMemoryHandleDesc hd{};
    hd.type = hipExternalMemoryHandleTypeD3D12Resource;
    hd.handle.win32.handle = h;
    hd.size = N;
    hd.flags = 0;
    hipExternalMemory_t ext{};
    HK(hipImportExternalMemory(&ext, &hd));

    void* p = nullptr;
    hipExternalMemoryBufferDesc bdsc{};
    bdsc.offset = 0; bdsc.size = N; bdsc.flags = 0;
    HK(hipExternalMemoryGetMappedBuffer(&p, ext, &bdsc));
    std::printf("mapped HIP pointer %p\n", p);

    // ---- HIP writes a pattern
    fill_kernel<<<(unsigned)((N + 255) / 256), 256>>>((unsigned char*)p, N, 0x40);
    HK(hipDeviceSynchronize());

    // ---- D3D12 readback
    D3D12_HEAP_PROPERTIES rp{}; rp.Type = D3D12_HEAP_TYPE_READBACK;
    D3D12_RESOURCE_DESC rd = bd; rd.Flags = D3D12_RESOURCE_FLAG_NONE;
    ComPtr<ID3D12Resource> rb;
    CK(dev->CreateCommittedResource(&rp, D3D12_HEAP_FLAG_NONE, &rd,
                                    D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&rb)));
    ComPtr<ID3D12CommandQueue> q;
    D3D12_COMMAND_QUEUE_DESC qd{}; qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    CK(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&q)));
    ComPtr<ID3D12CommandAllocator> alloc;
    CK(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc)));
    ComPtr<ID3D12GraphicsCommandList> cl;
    CK(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc.Get(), nullptr, IID_PPV_ARGS(&cl)));
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = buf.Get();
    b.Transition.StateBefore = D3D12_RESOURCE_STATE_COMMON;
    b.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    cl->ResourceBarrier(1, &b);
    cl->CopyBufferRegion(rb.Get(), 0, buf.Get(), 0, N);
    CK(cl->Close());
    ID3D12CommandList* lists[] = { cl.Get() };
    q->ExecuteCommandLists(1, lists);
    ComPtr<ID3D12Fence> f;
    CK(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&f)));
    HANDLE ev = CreateEvent(nullptr, FALSE, FALSE, nullptr);
    CK(q->Signal(f.Get(), 1));
    CK(f->SetEventOnCompletion(1, ev));
    WaitForSingleObject(ev, 10000);

    void* rp2 = nullptr;
    CK(rb->Map(0, nullptr, &rp2));
    const unsigned char* bytes = (const unsigned char*)rp2;
    bool ok = true;
    for (size_t i = 0; i < N; i++)
        if (bytes[i] != (unsigned char)(0x40 + (i & 7))) { ok = false; break; }
    std::printf("readback: %s (first %02x %02x %02x %02x)\n", ok ? "MATCH" : "MISMATCH",
                bytes[0], bytes[1], bytes[2], bytes[3]);
    rb->Unmap(0, nullptr);
    HK(hipDestroyExternalMemory(ext));
    CloseHandle(h);
    CloseHandle(ev);
    return ok ? 0 : 2;
}
