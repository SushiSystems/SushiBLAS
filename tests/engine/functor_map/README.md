# Tests of functor_map

The tests of the `functor_map` module, built into `sushiblas_functor_map_test_objects` and linked
into `sushiblas_engine_tests` by `sushiblas_add_test_program()` in `cmake/SushiBLASTests.cmake`. The source comments state
what a test checks; a section below holds why a test is written the way it is.
[`tests/README.md`](../../README.md) holds the reasoning the tests share, and
`modules/engine/engine_fixture/README.md` describes the fixture.

| File | Tests |
| --- | --- |
| `test_broadcast_part.cpp` | Tests the split a broadcast states for a [6, 4] shape with one vector the outer index selects and one the inner index selects: the outer index as axis, the band of the output, `A` and the outer vector, the inner vector whole, the cost of a part, no split for an operand past slot 255; and that a part over outer indices [2, 5) on the host queue writes those rows as a host loop does and no other |
| `test_broadcast_task.cpp` | Tests that a broadcast task over bound operands reads the table of each run and gives one result on the reference and the SYCL path, and that `launch(KernelRun&)` writes what the pair form writes |
| `test_index_task.cpp` | Tests that an index task gives one result on the reference and the SYCL path, that the host body of a late count reads its width when it runs, and that `launch(KernelRun&)` of `IndexTask` and `TypedIndexTask` writes what the pair form writes |
| `test_functor_binding.cpp` | Tests that declare_functor binds a bundle's reads, then its updates, then its writes, and holds a bare functor unchanged |
| `test_map_operand.cpp` | Tests that a bound operand reads the slot and offset of the table it is given, and one with no storage null |
| `test_zip_part.cpp` | Tests the split a zip states: every operand read and written as its band; and that a part over [2, 5) on the host queue updates those elements of both operands and no other |
| `test_map_part.cpp` | Tests the split a map states: its elements as axis, the band of each operand, the cost of an element, no split for a functor with heap state or an operand past slot 255; and that a part over [3, 7) on the host queue writes those elements and no other |
| `test_map_task.cpp` | Tests that a map task and a zip task give one result on the reference and the SYCL path, that a map task reads the table of each run, and that `launch(KernelRun&)` of both writes what the pair form writes |
| `test_read_binding/test_read_binding.cpp` | Tests bind_reads, the bundle that declares and binds the tensors an element functor reads, and that a declared read resolves to the address a run hands it |
| `test_read_binding/test_include_order.cpp` | Tests that a seam defined before `write_binding.hpp` is included still checks a write bundle's reads |
| `test_scalar.cpp` | Tests that ElementScalar holds one parameter in every element type, integers saturated |
| `test_scalar_binding.cpp` | Tests that bound scalars reach the functor after its elements, narrowed to their type |
| `test_write_binding.cpp` | Tests bind_writes, the bundle that declares the tensors an element functor writes |
| `compile_broadcast_task.cpp` | Checks that `broadcast_task.hpp` compiles on its own; compiled, never run |
| `compile_functor_map_log_category.cpp` | Checks at compile time that the log category names its module and the project; compiled, never run |
| `test_update_binding.cpp` | Tests bind_updates, the bundle that declares the tensors an element functor reads and writes |
