# sushiblas

The library a consumer links. `CMakeLists.txt` composes the `sushiblas` shared library from the
object library of every module, installs it (the DLL and its import library on Windows, the
shared object on Linux) with the headers of the modules that are not internal, and exports
`SushiBLAS::sushiblas` with the two SYCL targets of `cmake/SyclTarget.cmake`:
`SushiBLAS::sycl_headers`, which the library links, and `SushiBLAS::device_code`, which a
consumer's unit that instantiates a kernel compiles with. In a distributed build the library also
hands a consumer `SushiRuntime::distributed` and `SB_DISTRIBUTED`, which the cluster headers in
`SushiBLAS.hpp` need. The library exports only what the
public headers mark `SB_API` (`<SushiBLAS/core/export.hpp>`).

The module has no header and no source of its own, and declares no dependency: it reads the
object libraries and include roots that `sushiblas_add_module()` records
(`cmake/SushiBLASModule.cmake`). The header a consumer includes is the project umbrella,
`<SushiBLAS/SushiBLAS.hpp>`, in the `umbrella` module.
