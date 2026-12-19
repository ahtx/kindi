"""Minimal Vulkan compute runtime for Kindi (prototype): device pick, buffers, compute pipelines, timed dispatch.

Python binding: the `vulkan` package (cffi over the system Vulkan loader). Copyright (c) 2026 Amir Husain.
SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
"""
import os
import struct

import numpy as np
import vulkan as vk
from vulkan import ffi


NVIDIA = 0x10de
BUSY_FRACTION = 0.5         # a discrete card with more than this share of its memory in use, or less than BUSY_FREE
BUSY_FREE = 1 << 30         # free (cards over 2 GB only), is held by another program (an iGPU's figure is shared system memory: not counted)
UPLOAD_CHUNK = 64 << 20     # one copy submission at most: no single GPU job runs long (amdgpu job timeout)


def fence_timeout_s():
    """seconds a submission may take before the engine reports a stuck GPU (KINDI_VK_TIMEOUT, default 20; one token is
    milliseconds, and the amdgpu kernel driver resets a compute job after 10-60 s)"""
    return float(os.environ.get("KINDI_VK_TIMEOUT", "20"))


class GpuHang(RuntimeError):
    """a submission did not finish: the GPU hung, was reset, or was lost"""


def wait_fence(dev, fence, what):
    try:
        vk.vkWaitForFences(dev.d, 1, [fence], True, int(fence_timeout_s() * 1e9))
    except vk.VkTimeout:
        raise GpuHang("%s: %s did not finish in %.0f s (KINDI_VK_TIMEOUT); the GPU may be hung: check 'sudo dmesg | grep "
                      "amdgpu' (or the driver's log) before running again" % (dev.name, what, fence_timeout_s()))
    except vk.VkErrorDeviceLost:
        raise GpuHang("%s: the device was lost during %s (a GPU hang or reset). Check 'sudo dmesg'; if the driver's reset "
                      "failed, the card needs a reboot before it can be used again" % (dev.name, what))


def is_cuda_card(d):
    """an NVIDIA card on NVIDIA's own driver: Kindi's CUDA engine is the one for it"""
    return d["vendor"] == NVIDIA and d.get("driver_id") in (None, vk.VK_DRIVER_ID_NVIDIA_PROPRIETARY)


def choose(devs):
    """the device for no explicit choice. devs: dicts with name, type, vendor, driver_id, vram, used (bytes in use on the
    card by any program, None when the driver does not report it). Never a software device, never an NVIDIA card with
    CUDA, never a discrete card whose memory another program holds; then discrete before integrated, then the most memory."""
    why = []
    ok = []
    for i, d in enumerate(devs):
        if d["type"] == vk.VK_PHYSICAL_DEVICE_TYPE_CPU:
            why.append("%d %s: software" % (i, d["name"]))
        elif is_cuda_card(d):
            why.append("%d %s: NVIDIA with CUDA (Kindi's CUDA engine runs it; KINDI_VULKAN_DEVICE=%d forces Vulkan)" % (
                i, d["name"], i))
        elif d["type"] == vk.VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU and d.get("used") is not None and d["vram"] and (
                d["used"] > BUSY_FRACTION * d["vram"] or (d["vram"] > 2 * BUSY_FREE and d["vram"] - d["used"] < BUSY_FREE)):
            why.append("%d %s: %.1f of %.1f GB in use by another program" % (i, d["name"], d["used"] / 2 ** 30,
                                                                            d["vram"] / 2 ** 30))
        else:
            ok.append(i)
    if not ok:
        raise ValueError("no Vulkan device to choose on its own (%s); set KINDI_VULKAN_DEVICE (index or part of the "
                         "name) or --device" % "; ".join(why))
    return max(ok, key=lambda i: (devs[i]["type"] == vk.VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU, devs[i]["vram"]))


def describe(pd):
    """the facts choose() needs about one physical device"""
    p = vk.vkGetPhysicalDeviceProperties(pd)
    mp = vk.vkGetPhysicalDeviceMemoryProperties(pd)
    heaps = [h for h in range(mp.memoryHeapCount) if mp.memoryHeaps[h].flags & vk.VK_MEMORY_HEAP_DEVICE_LOCAL_BIT]
    d = {"name": ffi.string(p.deviceName).decode() if not isinstance(p.deviceName, str) else p.deviceName,
         "type": p.deviceType, "vendor": p.vendorID, "driver_id": None,
         "vram": max([mp.memoryHeaps[h].size for h in heaps] or [0]), "used": None}
    try:
        exts = {e.extensionName if isinstance(e.extensionName, str) else ffi.string(e.extensionName).decode()
                for e in vk.vkEnumerateDeviceExtensionProperties(pd, None)}
    except Exception:
        exts = set()
    if p.apiVersion >= vk.VK_MAKE_VERSION(1, 2, 0) or "VK_KHR_driver_properties" in exts:
        try:
            dp = vk.VkPhysicalDeviceDriverProperties()
            vk.vkGetPhysicalDeviceProperties2(pd, vk.VkPhysicalDeviceProperties2(pNext=dp))
            d["driver_id"] = dp.driverID
        except Exception:
            pass
    if "VK_EXT_memory_budget" in exts:
        try:
            b = vk.VkPhysicalDeviceMemoryBudgetPropertiesEXT()
            vk.vkGetPhysicalDeviceMemoryProperties2(pd, vk.VkPhysicalDeviceMemoryProperties2(pNext=b))
            # in use on the card: the driver's usage figure, or the part of the heap not in this process's budget
            d["used"] = max([max(b.heapUsage[h], mp.memoryHeaps[h].size - b.heapBudget[h]) for h in heaps] or [0])
        except Exception:
            pass
    return d


def select(pds, pick=None):
    """the index of the device to use: pick (index or part of the name), else KINDI_VULKAN_DEVICE, else choose()"""
    if pick is None:
        pick = os.environ.get("KINDI_VULKAN_DEVICE") or None
    if isinstance(pick, str) and pick.isdigit():
        pick = int(pick)
    if isinstance(pick, int):
        if not 0 <= pick < len(pds):
            raise ValueError("Vulkan device %d: there are %d (kindi.vk.vkc.list_devices())" % (pick, len(pds)))
        return pick
    if pick:
        names = [describe(p)["name"] for p in pds]
        idx = next((i for i, n in enumerate(names) if pick.lower() in n.lower()), -1)
        if idx < 0:
            raise ValueError("no Vulkan device with %r in its name (%s)" % (pick, ", ".join(names)))
        return idx
    return choose([describe(p) for p in pds])


def selected(pick=None):
    """(index, name) of the device the engine would use, without opening it (the installer prints it)"""
    inst = vk.vkCreateInstance(vk.VkInstanceCreateInfo(
        pApplicationInfo=vk.VkApplicationInfo(pApplicationName="kindi", apiVersion=vk.VK_MAKE_VERSION(1, 3, 0))), None)
    try:
        pds = vk.vkEnumeratePhysicalDevices(inst)
        i = select(pds, pick)
        return i, describe(pds[i])["name"]
    finally:
        vk.vkDestroyInstance(inst, None)


def list_devices():
    inst = vk.vkCreateInstance(vk.VkInstanceCreateInfo(
        pApplicationInfo=vk.VkApplicationInfo(pApplicationName="kindi", apiVersion=vk.VK_MAKE_VERSION(1, 1, 0))), None)
    out = []
    for pd in vk.vkEnumeratePhysicalDevices(inst):
        p = vk.vkGetPhysicalDeviceProperties(pd)
        out.append((p.deviceName, p.deviceType, p.apiVersion, p.vendorID))
    vk.vkDestroyInstance(inst, None)
    return out


# VkPipelineShaderStageCreateFlagBits REQUIRE_FULL_SUBGROUPS (Vulkan 1.3; the binding names it but its value is None)
FULL_SUBGROUPS = 0x2


class OutOfMemory(MemoryError):
    """a Vulkan allocation failed: the message names the device, the request and what to change"""


class Buf(object):
    def __init__(self, dev, nbytes, host=False):
        self.dev, self.nbytes, self.host = dev, nbytes, host
        self.buf = vk.vkCreateBuffer(dev.d, vk.VkBufferCreateInfo(
            size=nbytes, usage=vk.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | vk.VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
            vk.VK_BUFFER_USAGE_TRANSFER_DST_BIT, sharingMode=vk.VK_SHARING_MODE_EXCLUSIVE), None)
        req = vk.vkGetBufferMemoryRequirements(dev.d, self.buf)
        want = (vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | vk.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) if host \
            else vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
        try:
            self.mem = vk.vkAllocateMemory(dev.d, vk.VkMemoryAllocateInfo(
                allocationSize=req.size, memoryTypeIndex=dev.memtype(req.memoryTypeBits, want, host)), None)
        except (vk.VkErrorOutOfDeviceMemory, vk.VkErrorOutOfHostMemory) as e:
            vk.vkDestroyBuffer(dev.d, self.buf, None)
            raise OutOfMemory("%s: out of %s memory allocating %.0f MB (the card has %.2f GB): use a smaller --ctx "
                              "or the 2B model, or close other programs on the card (%s)" % (
                                  dev.name, "host" if host else "device", req.size / 1e6, dev.vram() / 2 ** 30,
                                  type(e).__name__))
        vk.vkBindBufferMemory(dev.d, self.buf, self.mem, 0)

    def free(self):
        vk.vkDestroyBuffer(self.dev.d, self.buf, None)
        vk.vkFreeMemory(self.dev.d, self.mem, None)

    def map(self):
        """persistent mapping of a host buffer: a writable cffi buffer"""
        if getattr(self, "_map", None) is None:
            self._map = vk.vkMapMemory(self.dev.d, self.mem, 0, self.nbytes, 0)
        return self._map

    def write_host(self, arr):
        raw = np.ascontiguousarray(arr).view(np.uint8).reshape(-1)
        p = vk.vkMapMemory(self.dev.d, self.mem, 0, self.nbytes, 0)
        ffi.memmove(p, raw.tobytes(), raw.size)
        vk.vkUnmapMemory(self.dev.d, self.mem)

    def read_host(self, dtype, n):
        p = vk.vkMapMemory(self.dev.d, self.mem, 0, self.nbytes, 0)
        out = np.frombuffer(p, dtype, n).copy()
        vk.vkUnmapMemory(self.dev.d, self.mem)
        return out


class Device(object):
    def __init__(self, pick=None, want_dot=False, want_coop=False):
        """want_dot: True = the integer dot product shader when the device has it; "auto" = only when the device
        runs it in hardware (RADV exposes it on Polaris / GCN 4 as an emulation, where the plain shader is the path)"""
        self.inst = vk.vkCreateInstance(vk.VkInstanceCreateInfo(
            pApplicationInfo=vk.VkApplicationInfo(pApplicationName="kindi", apiVersion=vk.VK_MAKE_VERSION(1, 3, 0))), None)
        pds = vk.vkEnumeratePhysicalDevices(self.inst)
        props = [vk.vkGetPhysicalDeviceProperties(p) for p in pds]
        idx = select(pds, pick)
        self.pd, self.props = pds[idx], props[idx]
        self.name = self.props.deviceName
        self.ts_period = self.props.limits.timestampPeriod
        self.mem = vk.vkGetPhysicalDeviceMemoryProperties(self.pd)
        qfs = vk.vkGetPhysicalDeviceQueueFamilyProperties(self.pd)
        # a compute family without graphics when there is one (async compute), else any compute family
        cand = [i for i, q in enumerate(qfs) if q.queueFlags & vk.VK_QUEUE_COMPUTE_BIT]
        self.qf = next((i for i in cand if not qfs[i].queueFlags & vk.VK_QUEUE_GRAPHICS_BIT), cand[0])
        self.ts_valid = qfs[self.qf].timestampValidBits
        try:
            self.exts = {e.extensionName if isinstance(e.extensionName, str) else ffi.string(e.extensionName).decode()
                         for e in vk.vkEnumerateDeviceExtensionProperties(self.pd, None)}
        except Exception:
            self.exts = set()
        self.subgroup_size, self.clustered, self.shuffle = self._subgroup()
        self.shared_bytes = self.props.limits.maxComputeSharedMemorySize
        if os.environ.get("KINDI_VK_NOSUB"):        # the shared-memory forms of the subgroup shaders
            self.clustered = self.shuffle = False
        pn = ffi.NULL
        self.dot = False
        if want_dot and self.props.apiVersion >= vk.VK_MAKE_VERSION(1, 3, 0) and self._has_dot() \
                and (want_dot != "auto" or self._dot_accelerated()):
            self.dot = True
        # subgroup shaders assume gl_SubgroupSize lanes per subgroup; a driver that may compile them narrower
        # (Intel picks SIMD8 / 16 / 32 per shader) gets the size required on those pipelines
        self.sub_ctl = self.shuffle or self.clustered
        self.sub_ctl = self.sub_ctl and self._size_control()
        if self.dot or self.sub_ctl:
            pn = vk.VkPhysicalDeviceVulkan13Features(shaderIntegerDotProduct=self.dot,
                                                     subgroupSizeControl=self.sub_ctl, computeFullSubgroups=self.sub_ctl)
        exts = []
        self.coop = bool(want_coop) and self._has_coop_int8()
        if self.coop:       # int8 cooperative matrices: the extension, its feature, int8 and the Vulkan memory model
            exts = ["VK_KHR_cooperative_matrix"]
            pn = vk.VkPhysicalDeviceVulkan12Features(shaderInt8=True, vulkanMemoryModel=True, pNext=pn)
            pn = vk.VkPhysicalDeviceCooperativeMatrixFeaturesKHR(cooperativeMatrix=True, pNext=pn)
        self._feat = pn
        self.d = vk.vkCreateDevice(self.pd, vk.VkDeviceCreateInfo(
            pNext=pn, queueCreateInfoCount=1, pQueueCreateInfos=[vk.VkDeviceQueueCreateInfo(
                queueFamilyIndex=self.qf, queueCount=1, pQueuePriorities=[1.0])],
            enabledExtensionCount=len(exts), ppEnabledExtensionNames=exts or None), None)
        self.q = vk.vkGetDeviceQueue(self.d, self.qf, 0)
        self.pool = vk.vkCreateCommandPool(self.d, vk.VkCommandPoolCreateInfo(
            queueFamilyIndex=self.qf, flags=vk.VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT), None)
        self._keep = []
        self.dpool = vk.vkCreateDescriptorPool(self.d, vk.VkDescriptorPoolCreateInfo(
            maxSets=4096, poolSizeCount=1, pPoolSizes=[vk.VkDescriptorPoolSize(
                vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4096 * 8)], flags=0), None)
        self.nsets = 0

    def _subgroup(self):
        """(subgroup size, clustered operations in compute shaders) from VkPhysicalDeviceSubgroupProperties"""
        try:
            sp = vk.VkPhysicalDeviceSubgroupProperties()
            vk.vkGetPhysicalDeviceProperties2(self.pd, vk.VkPhysicalDeviceProperties2(pNext=sp))
            comp = bool(sp.supportedStages & vk.VK_SHADER_STAGE_COMPUTE_BIT)
            ops = sp.supportedOperations
            shuf = vk.VK_SUBGROUP_FEATURE_BASIC_BIT | vk.VK_SUBGROUP_FEATURE_SHUFFLE_BIT | vk.VK_SUBGROUP_FEATURE_ARITHMETIC_BIT
            return (sp.subgroupSize, comp and bool(ops & vk.VK_SUBGROUP_FEATURE_CLUSTERED_BIT) and sp.subgroupSize >= 4,
                    comp and ops & shuf == shuf and sp.subgroupSize >= 4)
        except Exception:
            return 0, False, False

    def _has_coop_int8(self):
        """VK_KHR_cooperative_matrix with 16 x 16 x 16 int8 x int8 -> int32 at subgroup scope, int8 arithmetic, the Vulkan
        memory model, and 256-lane work-groups made of 32- or 64-lane subgroups"""
        try:
            exts = {e.extensionName if isinstance(e.extensionName, str) else ffi.string(e.extensionName).decode()
                    for e in vk.vkEnumerateDeviceExtensionProperties(self.pd, None)}
            if "VK_KHR_cooperative_matrix" not in exts or self.subgroup_size not in (32, 64):
                return False
            f = vk.VkPhysicalDeviceCooperativeMatrixFeaturesKHR()
            f12 = vk.VkPhysicalDeviceVulkan12Features(pNext=f)
            vk.vkGetPhysicalDeviceFeatures2(self.pd, vk.VkPhysicalDeviceFeatures2(pNext=f12))
            if not (f.cooperativeMatrix and f12.shaderInt8 and f12.vulkanMemoryModel):
                return False
            get = vk.vkGetInstanceProcAddr(self.inst, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR")
            S8, S32 = vk.VK_COMPONENT_TYPE_SINT8_KHR, vk.VK_COMPONENT_TYPE_SINT32_KHR
            return any((c.MSize, c.NSize, c.KSize, c.AType, c.BType, c.CType, c.ResultType, c.scope) ==
                       (16, 16, 16, S8, S8, S32, S32, vk.VK_SCOPE_SUBGROUP_KHR) for c in get(self.pd))
        except Exception:
            return False

    def _has_dot(self):
        """the device supports shaderIntegerDotProduct (core in Vulkan 1.3)"""
        try:
            f13 = vk.VkPhysicalDeviceVulkan13Features()
            f2 = vk.VkPhysicalDeviceFeatures2(pNext=f13)
            vk.vkGetPhysicalDeviceFeatures2(self.pd, f2)
            return bool(f13.shaderIntegerDotProduct)
        except Exception:
            return False

    def _dot_accelerated(self):
        """the signed packed 4x8-bit dot product runs in hardware (VkPhysicalDeviceVulkan13Properties)"""
        try:
            p13 = vk.VkPhysicalDeviceVulkan13Properties()
            p2 = vk.VkPhysicalDeviceProperties2(pNext=p13)
            vk.vkGetPhysicalDeviceProperties2(self.pd, p2)
            return bool(p13.integerDotProduct4x8BitPackedSignedAccelerated)
        except Exception:
            return False

    def vram(self):
        """bytes of the largest device-local memory heap"""
        return max([self.mem.memoryHeaps[h].size for h in range(self.mem.memoryHeapCount)
                    if self.mem.memoryHeaps[h].flags & vk.VK_MEMORY_HEAP_DEVICE_LOCAL_BIT] or [0])

    def memtype(self, bits, want, host):
        for i in range(self.mem.memoryTypeCount):
            if bits & (1 << i) and (self.mem.memoryTypes[i].propertyFlags & want) == want:
                return i
        if not host:      # no pure device-local type (iGPU / lavapipe): fall back to host-visible
            return self.memtype(bits, vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | vk.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, True)
        raise RuntimeError("no suitable memory type")

    def upload(self, arr):
        """host array -> device-local buffer (through a staging buffer)"""
        raw = np.ascontiguousarray(arr).view(np.uint8).reshape(-1)
        st, dv = Buf(self, raw.size, host=True), Buf(self, raw.size)
        st.write_host(raw)
        for o in range(0, raw.size, UPLOAD_CHUNK):        # bounded copy jobs
            cb = self.cmd()
            vk.vkBeginCommandBuffer(cb, vk.VkCommandBufferBeginInfo(flags=vk.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT))
            vk.vkCmdCopyBuffer(cb, st.buf, dv.buf, 1, [vk.VkBufferCopy(o, o, min(UPLOAD_CHUNK, raw.size - o))])
            vk.vkEndCommandBuffer(cb)
            self.submit(cb)
        st.free()
        return dv

    def download(self, buf, dtype, n):
        nbytes = n * np.dtype(dtype).itemsize
        st = Buf(self, nbytes, host=True)
        cb = self.cmd()
        vk.vkBeginCommandBuffer(cb, vk.VkCommandBufferBeginInfo(flags=vk.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT))
        vk.vkCmdCopyBuffer(cb, buf.buf, st.buf, 1, [vk.VkBufferCopy(0, 0, nbytes)])
        vk.vkEndCommandBuffer(cb)
        self.submit(cb)
        out = st.read_host(dtype, n)
        st.free()
        return out

    def copy_bufs(self, pairs):
        """device copies (src, dst) of whole buffers, one submission"""
        cb = self.cmd()
        vk.vkBeginCommandBuffer(cb, vk.VkCommandBufferBeginInfo(flags=vk.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT))
        for src, dst in pairs:
            vk.vkCmdCopyBuffer(cb, src.buf, dst.buf, 1, [vk.VkBufferCopy(0, 0, dst.nbytes)])
        vk.vkEndCommandBuffer(cb)
        self.submit(cb)

    def cmd(self, secondary=False):
        return vk.vkAllocateCommandBuffers(self.d, vk.VkCommandBufferAllocateInfo(
            commandPool=self.pool, level=vk.VK_COMMAND_BUFFER_LEVEL_SECONDARY if secondary else
            vk.VK_COMMAND_BUFFER_LEVEL_PRIMARY, commandBufferCount=1))[0]

    def submit(self, cb):
        fence = vk.vkCreateFence(self.d, vk.VkFenceCreateInfo(), None)
        vk.vkQueueSubmit(self.q, 1, [vk.VkSubmitInfo(commandBufferCount=1, pCommandBuffers=[cb])], fence)
        wait_fence(self, fence, "a copy")
        vk.vkDestroyFence(self.d, fence, None)
        vk.vkFreeCommandBuffers(self.d, self.pool, 1, [cb])

    def _size_control(self):
        """the device can require subgroupSize lanes in full subgroups on compute pipelines (Vulkan 1.3)"""
        if self.props.apiVersion < vk.VK_MAKE_VERSION(1, 3, 0):
            return False
        try:
            f13 = vk.VkPhysicalDeviceVulkan13Features()
            vk.vkGetPhysicalDeviceFeatures2(self.pd, vk.VkPhysicalDeviceFeatures2(pNext=f13))
            sp = vk.VkPhysicalDeviceSubgroupSizeControlProperties()
            vk.vkGetPhysicalDeviceProperties2(self.pd, vk.VkPhysicalDeviceProperties2(pNext=sp))
            return bool(f13.subgroupSizeControl and f13.computeFullSubgroups
                        and sp.requiredSubgroupSizeStages & vk.VK_SHADER_STAGE_COMPUTE_BIT
                        and sp.minSubgroupSize <= self.subgroup_size <= sp.maxSubgroupSize
                        and sp.minSubgroupSize < sp.maxSubgroupSize)
        except Exception:
            return False

    @staticmethod
    def _uses_subgroups(blob):
        """the SPIR-V declares a GroupNonUniform capability (OpCapability 61 .. 68)"""
        w = np.frombuffer(blob, np.uint32)
        hit = np.flatnonzero(w[5:] == 0x00020011) + 6
        hit = hit[hit < len(w)]
        return bool(np.any((w[hit] >= 61) & (w[hit] <= 68)))

    def pipeline(self, spv_path, nbuf, push_bytes, spec=()):
        blob = open(spv_path, "rb").read()      # a bytes object's data is 8-byte aligned (pCode needs 4)
        self._keep.append(blob)
        sub = self.sub_ctl and self._uses_subgroups(blob)
        sm = vk.vkCreateShaderModule(self.d, vk.VkShaderModuleCreateInfo(
            codeSize=len(blob), pCode=blob), None)
        dsl = vk.vkCreateDescriptorSetLayout(self.d, vk.VkDescriptorSetLayoutCreateInfo(
            bindingCount=nbuf, pBindings=[vk.VkDescriptorSetLayoutBinding(
                binding=i, descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, descriptorCount=1,
                stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT) for i in range(nbuf)]), None)
        pcr = [vk.VkPushConstantRange(vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes)] if push_bytes else []
        pl = vk.vkCreatePipelineLayout(self.d, vk.VkPipelineLayoutCreateInfo(
            setLayoutCount=1, pSetLayouts=[dsl], pushConstantRangeCount=len(pcr), pPushConstantRanges=pcr or None), None)
        si = None
        if spec:        # int specialization constants, ids 0 ..
            blob = struct.pack("%di" % len(spec), *spec)
            data = ffi.new("char[]", blob)      # void* fields do not keep their target alive: hold it here
            entries = [vk.VkSpecializationMapEntry(i, 4 * i, 4) for i in range(len(spec))]
            si = vk.VkSpecializationInfo(mapEntryCount=len(spec), pMapEntries=entries, dataSize=len(blob), pData=data)
            self._keep.extend([data, entries, si])
        # keep every nested object alive in a local until the call returns (the binding copies structs by value)
        name = ffi.new("char[]", b"main")
        rs, flags = ffi.NULL, 0
        if sub:
            rs = vk.VkPipelineShaderStageRequiredSubgroupSizeCreateInfo(requiredSubgroupSize=self.subgroup_size)
            flags = FULL_SUBGROUPS
            self._keep.append(rs)
        stage = vk.VkPipelineShaderStageCreateInfo(pNext=rs, flags=flags, stage=vk.VK_SHADER_STAGE_COMPUTE_BIT, module=sm,
                                                   pName=name, pSpecializationInfo=si if si is not None else ffi.NULL)
        cinfo = vk.VkComputePipelineCreateInfo(stage=stage, layout=pl)
        pipe = vk.vkCreateComputePipelines(self.d, None, 1, [cinfo], None)[0]
        self._keep.extend([name, stage, cinfo])
        pp = Pipe(self, pipe, pl, dsl, nbuf)
        pp.push_bytes = push_bytes
        return pp

    def run(self, pipe, bufs, push, groups, reps=1, timed=False):
        """dispatch `reps` times in one command buffer; returns the GPU seconds per dispatch when timed"""
        ds = pipe.set(bufs)
        cb = self.cmd()
        vk.vkBeginCommandBuffer(cb, vk.VkCommandBufferBeginInfo(flags=vk.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT))
        qp = None
        if timed:
            qp = vk.vkCreateQueryPool(self.d, vk.VkQueryPoolCreateInfo(
                queryType=vk.VK_QUERY_TYPE_TIMESTAMP, queryCount=2), None)
            vk.vkCmdResetQueryPool(cb, qp, 0, 2)
        vk.vkCmdBindPipeline(cb, vk.VK_PIPELINE_BIND_POINT_COMPUTE, pipe.p)
        vk.vkCmdBindDescriptorSets(cb, vk.VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pl, 0, 1, [ds], 0, None)
        vk.vkCmdPushConstants(cb, pipe.pl, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, len(push), ffi.new("char[]", push))
        if timed:
            vk.vkCmdWriteTimestamp(cb, vk.VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0)
        for _ in range(reps):
            vk.vkCmdDispatch(cb, groups[0], groups[1] if len(groups) > 1 else 1, 1)
            vk.vkCmdPipelineBarrier(cb, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                    0, 1, [vk.VkMemoryBarrier(srcAccessMask=vk.VK_ACCESS_SHADER_WRITE_BIT,
                                                              dstAccessMask=vk.VK_ACCESS_SHADER_READ_BIT |
                                                              vk.VK_ACCESS_SHADER_WRITE_BIT)], 0, None, 0, None)
        if timed:
            vk.vkCmdWriteTimestamp(cb, vk.VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1)
        vk.vkEndCommandBuffer(cb)
        self.submit(cb)
        if not timed:
            return None
        res = ffi.new("uint64_t[2]")
        vk.vkGetQueryPoolResults(self.d, qp, 0, 2, 16, res, 8, vk.VK_QUERY_RESULT_64_BIT | vk.VK_QUERY_RESULT_WAIT_BIT)
        t = (res[0], res[1])
        vk.vkDestroyQueryPool(self.d, qp, None)
        return (t[1] - t[0]) * self.ts_period * 1e-9 / reps


class Pipe(object):
    def __init__(self, dev, p, pl, dsl, nbuf):
        self.dev, self.p, self.pl, self.dsl, self.nbuf = dev, p, pl, dsl, nbuf

    def set(self, bufs):
        dv = self.dev
        d = dv.d
        if dv.nsets >= 4000:        # one-off runs (tests, benchmarks) recycle; recorded graphs must stay below this
            vk.vkResetDescriptorPool(d, dv.dpool, 0)
            dv.nsets = 0
        dv.nsets += 1
        ds = vk.vkAllocateDescriptorSets(d, vk.VkDescriptorSetAllocateInfo(
            descriptorPool=dv.dpool, descriptorSetCount=1, pSetLayouts=[self.dsl]))[0]
        infos = [[vk.VkDescriptorBufferInfo(b.buf, 0, 0xFFFFFFFFFFFFFFFF)] for b in bufs]
        dv._keep.append(infos) if False else None
        vk.vkUpdateDescriptorSets(d, len(bufs), [vk.VkWriteDescriptorSet(
            dstSet=ds, dstBinding=i, descriptorCount=1, descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            pBufferInfo=infos[i]) for i in range(len(bufs))], 0, None)
        return ds


class Graph(object):
    """a recorded sequence of dispatches (one command buffer, replayed with run()); every dispatch is followed by a
    memory barrier. Device buffers and push constants are fixed at record time; per-run values go through buffers."""

    def __init__(self, dev, secondary=False):
        self.dev = dev
        self.cb = dev.cmd(secondary=secondary)
        if secondary:        # executed from primary graphs (chain()), any number of times
            inh = vk.VkCommandBufferInheritanceInfo()
            self._inh = inh
            vk.vkBeginCommandBuffer(self.cb, vk.VkCommandBufferBeginInfo(pInheritanceInfo=inh))
        else:
            vk.vkBeginCommandBuffer(self.cb, vk.VkCommandBufferBeginInfo())
        self.n = 0
        self.fence = vk.vkCreateFence(dev.d, vk.VkFenceCreateInfo(), None)
        self.barrier = vk.VkMemoryBarrier(srcAccessMask=vk.VK_ACCESS_SHADER_WRITE_BIT,
                                          dstAccessMask=vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_SHADER_WRITE_BIT)
        self._last = None
        self.name_log = []
        self.qp = None
        if os.environ.get("KINDI_VK_PROFILE"):      # a timestamp after every dispatch: profile() sums the GPU time per shader
            self.qp = vk.vkCreateQueryPool(dev.d, vk.VkQueryPoolCreateInfo(queryType=vk.VK_QUERY_TYPE_TIMESTAMP,
                                                                         queryCount=8192), None)
            vk.vkCmdResetQueryPool(self.cb, self.qp, 0, 8192)
            vk.vkCmdWriteTimestamp(self.cb, vk.VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, self.qp, 0)

    def dispatch(self, pipe, bufs, push, groups):
        if self.n >= int(os.environ.get("KINDI_VK_NDISP", "1000000")):     # debugging: record only the first n
            return
        self.name_log.append(getattr(pipe, "name", "?"))
        if len(push) > pipe.push_bytes or len(bufs) != pipe.nbuf:
            raise ValueError("%s: %d push bytes for a %d-byte range, %d buffers for %d bindings" % (
                getattr(pipe, "name", "?"), len(push), pipe.push_bytes, len(bufs), pipe.nbuf))
        cb = self.cb
        ds = pipe.set(bufs)
        if self._last is not pipe:
            vk.vkCmdBindPipeline(cb, vk.VK_PIPELINE_BIND_POINT_COMPUTE, pipe.p)
            self._last = pipe
        vk.vkCmdBindDescriptorSets(cb, vk.VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pl, 0, 1, [ds], 0, None)
        if push:
            vk.vkCmdPushConstants(cb, pipe.pl, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, len(push), ffi.new("char[]", push))
        vk.vkCmdDispatch(cb, groups[0], groups[1] if len(groups) > 1 else 1, groups[2] if len(groups) > 2 else 1)
        vk.vkCmdPipelineBarrier(cb, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                0, 1, [self.barrier], 0, None, 0, None)
        self.n += 1
        if self.qp is not None and self.n < 8192:
            vk.vkCmdWriteTimestamp(cb, vk.VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, self.qp, self.n)

    def copy(self, src, dst, nbytes):
        vk.vkCmdCopyBuffer(self.cb, src.buf, dst.buf, 1, [vk.VkBufferCopy(0, 0, nbytes)])
        vk.vkCmdPipelineBarrier(self.cb, vk.VK_PIPELINE_STAGE_TRANSFER_BIT, vk.VK_PIPELINE_STAGE_HOST_BIT |
                                vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, [vk.VkMemoryBarrier(
                                    srcAccessMask=vk.VK_ACCESS_TRANSFER_WRITE_BIT,
                                    dstAccessMask=vk.VK_ACCESS_HOST_READ_BIT | vk.VK_ACCESS_SHADER_READ_BIT)], 0, None, 0, None)
        self._last = None

    def execute(self, sec):
        vk.vkCmdExecuteCommands(self.cb, 1, [sec.cb])
        vk.vkCmdPipelineBarrier(self.cb, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                0, 1, [self.barrier], 0, None, 0, None)
        self._last = None

    def end(self):
        vk.vkEndCommandBuffer(self.cb)

    def profile(self):
        """{shader name: [GPU seconds, dispatches]} of the last run (KINDI_VK_PROFILE=1 at record time)"""
        n = min(self.n, 8191)
        res = ffi.new("uint64_t[%d]" % (n + 1))
        vk.vkGetQueryPoolResults(self.dev.d, self.qp, 0, n + 1, 8 * (n + 1), res, 8,
                                 vk.VK_QUERY_RESULT_64_BIT | vk.VK_QUERY_RESULT_WAIT_BIT)
        out = {}
        for k in range(n):
            e = out.setdefault(self.name_log[k], [0.0, 0])
            e[0] += (res[k + 1] - res[k]) * self.dev.ts_period * 1e-9
            e[1] += 1
        return out

    def run(self):
        d = self.dev
        vk.vkResetFences(d.d, 1, [self.fence])
        vk.vkQueueSubmit(d.q, 1, [vk.VkSubmitInfo(commandBufferCount=1, pCommandBuffers=[self.cb])], self.fence)
        wait_fence(d, self.fence, "a token step")
