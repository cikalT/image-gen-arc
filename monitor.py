"""Hardware readings for the monitor bar: CPU, RAM and the GPU.

GPU load and VRAM come from Intel Level Zero Sysman (ze_loader.dll, shipped
with the Arc driver). GPU temperature comes from the WDDM adapter perf data,
the source Task Manager uses. Each source is optional: a value that cannot be
read is reported as None.

Run `python monitor.py` to print live readings.
"""

import ctypes
import time
from ctypes import byref, c_uint32, c_uint64, c_void_p

import psutil

ZES_STRUCTURE_TYPE_MEM_STATE = 0x1E
ZES_STRUCTURE_TYPE_ENGINE_PROPERTIES = 0x5
# The *_ALL engine groups. The plain ALL group averages every engine and reads
# about 18 % while the compute engine is saturated, so it is not used.
ZES_LOAD_GROUPS = {1: "compute", 2: "media", 12: "render"}

KMTQAITYPE_ADAPTERREGISTRYINFO = 8
KMTQAITYPE_ADAPTERPERFDATA = 62
MAX_ADAPTERS = 16


class ZesMemState(ctypes.Structure):
    _fields_ = [("stype", c_uint32), ("pNext", c_void_p), ("health", c_uint32), ("free", c_uint64), ("size", c_uint64)]


class ZesEngineProperties(ctypes.Structure):
    _fields_ = [("stype", c_uint32), ("pNext", c_void_p), ("type", c_uint32), ("onSubdevice", ctypes.c_uint8), ("subdeviceId", c_uint32)]


class ZesEngineStats(ctypes.Structure):
    _fields_ = [("activeTime", c_uint64), ("timestamp", c_uint64)]


class KmtAdapterInfo(ctypes.Structure):
    _fields_ = [("hAdapter", ctypes.c_uint), ("luidLow", ctypes.c_ulong), ("luidHigh", ctypes.c_long), ("numOfSources", ctypes.c_ulong), ("precisePresent", ctypes.c_int)]


class KmtEnumAdapters2(ctypes.Structure):
    _fields_ = [("numAdapters", ctypes.c_ulong), ("pAdapters", ctypes.POINTER(KmtAdapterInfo))]


class KmtQueryAdapterInfo(ctypes.Structure):
    _fields_ = [("hAdapter", ctypes.c_uint), ("type", ctypes.c_uint), ("pData", c_void_p), ("dataSize", ctypes.c_uint)]


class KmtAdapterRegistryInfo(ctypes.Structure):
    _fields_ = [("adapterString", ctypes.c_wchar * 260), ("biosString", ctypes.c_wchar * 260), ("dacType", ctypes.c_wchar * 260), ("chipType", ctypes.c_wchar * 260)]


class KmtAdapterPerfData(ctypes.Structure):
    _fields_ = [
        ("physicalAdapterIndex", ctypes.c_ulong),
        ("memoryFrequency", ctypes.c_ulonglong),
        ("maxMemoryFrequency", ctypes.c_ulonglong),
        ("maxMemoryFrequencyOC", ctypes.c_ulonglong),
        ("memoryBandwidth", ctypes.c_ulonglong),
        ("pcieBandwidth", ctypes.c_ulonglong),
        ("fanRPM", ctypes.c_ulong),
        ("power", ctypes.c_ulong),
        ("temperature", ctypes.c_ulong),
        ("powerStateOverride", ctypes.c_ubyte),
    ]


class KmtCloseAdapter(ctypes.Structure):
    _fields_ = [("hAdapter", ctypes.c_uint)]


def _zes_handles(function, *parent):
    count = c_uint32(0)
    if function(*parent, byref(count), None) or not count.value:
        return []
    handles = (c_void_p * count.value)()
    if function(*parent, byref(count), handles):
        return []
    return [c_void_p(handle) for handle in handles]


def open_sysman():
    """Returns a function reading {gpu_load, vram_used, vram_total}, or None."""
    try:
        ze = ctypes.WinDLL("ze_loader.dll")
    except (OSError, AttributeError):
        return None
    if ze.zesInit(0):
        return None

    for driver in _zes_handles(ze.zesDriverGet):
        for device in _zes_handles(ze.zesDeviceGet, driver):
            memory_modules = _zes_handles(ze.zesDeviceEnumMemoryModules, device)
            if not memory_modules:
                continue
            engines = []
            for engine in _zes_handles(ze.zesDeviceEnumEngineGroups, device):
                properties = ZesEngineProperties(stype=ZES_STRUCTURE_TYPE_ENGINE_PROPERTIES)
                if not ze.zesEngineGetProperties(engine, byref(properties)) and properties.type in ZES_LOAD_GROUPS:
                    engines.append(engine)
            return _sysman_reader(ze, memory_modules[0], engines)
    return None


def _sysman_reader(ze, memory, engines):
    previous = {}

    def read():
        reading = {"gpu_load": None, "vram_used": None, "vram_total": None}
        state = ZesMemState(stype=ZES_STRUCTURE_TYPE_MEM_STATE)
        if not ze.zesMemoryGetState(memory, byref(state)) and state.size:
            reading["vram_total"] = state.size
            reading["vram_used"] = state.size - state.free
        for index, engine in enumerate(engines):
            stats = ZesEngineStats()
            if ze.zesEngineGetActivity(engine, byref(stats)):
                continue
            last = previous.get(index)
            previous[index] = (stats.activeTime, stats.timestamp)
            if last and stats.timestamp > last[1]:
                load = 100 * (stats.activeTime - last[0]) / (stats.timestamp - last[1])
                reading["gpu_load"] = max(reading["gpu_load"] or 0, min(100, max(0, load)))
        return reading

    return read


def open_adapter_perf():
    """Returns (adapter name, function reading the temperature in °C), or None."""
    try:
        gdi = ctypes.WinDLL("gdi32.dll")
    except (OSError, AttributeError):
        return None
    adapters = (KmtAdapterInfo * MAX_ADAPTERS)()
    listing = KmtEnumAdapters2(MAX_ADAPTERS, adapters)
    if gdi.D3DKMTEnumAdapters2(byref(listing)):
        return None

    def query(handle, info_type, data):
        request = KmtQueryAdapterInfo(handle, info_type, ctypes.cast(byref(data), c_void_p), ctypes.sizeof(data))
        return gdi.D3DKMTQueryAdapterInfo(byref(request)) == 0

    chosen = None
    for adapter in adapters[: listing.numAdapters]:
        perf = KmtAdapterPerfData()
        if chosen is None and query(adapter.hAdapter, KMTQAITYPE_ADAPTERPERFDATA, perf) and perf.temperature:
            chosen = adapter.hAdapter
        else:
            gdi.D3DKMTCloseAdapter(byref(KmtCloseAdapter(adapter.hAdapter)))
    if chosen is None:
        return None

    registry = KmtAdapterRegistryInfo()
    name = registry.adapterString if query(chosen, KMTQAITYPE_ADAPTERREGISTRYINFO, registry) else None

    def read_temperature():
        perf = KmtAdapterPerfData()
        if query(chosen, KMTQAITYPE_ADAPTERPERFDATA, perf) and perf.temperature:
            return perf.temperature / 10
        return None

    return name, read_temperature


def create_reader():
    """Returns a function producing one dict with every reading."""
    read_sysman = open_sysman()
    adapter = open_adapter_perf()
    gpu_name, read_temperature = adapter or (None, None)
    psutil.cpu_percent(None)

    def read():
        memory = psutil.virtual_memory()
        reading = {
            "cpu_load": psutil.cpu_percent(None),
            "cpu_threads": psutil.cpu_count(),
            "ram_used": memory.total - memory.available,
            "ram_total": memory.total,
            "gpu_name": gpu_name,
            "gpu_temp": read_temperature() if read_temperature else None,
            "gpu_load": None,
            "vram_used": None,
            "vram_total": None,
        }
        if read_sysman:
            reading.update(read_sysman())
        return reading

    return read


if __name__ == "__main__":
    read = create_reader()
    while True:
        time.sleep(1)
        print(read())
