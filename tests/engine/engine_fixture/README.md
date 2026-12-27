# Tests of engine_fixture

The tests of the `engine_fixture` module, built into `sushiblas_engine_fixture_test_objects` and linked
into `sushiblas_engine_tests` by `sushiblas_add_test_program()` in `cmake/SushiBLASTests.cmake`. The source comments state
what a test checks; a section below holds why a test is written the way it is.
[`tests/README.md`](../../README.md) holds the reasoning the tests share, and
`modules/engine/engine_fixture/README.md` describes the fixture.

| File | Tests |
| --- | --- |
| `test_sushiblas_test.cpp` | Tests that SushiBLASTest rebuilds its engine and graph in another layout, forwards the mode to the engine and the recorder, and initialises tensors |
| `test_host_engine_test.cpp` | Tests that HostEngineTest gives a test a host engine, a recorder that runs on the host and read-back by memcpy |
| `test_host_recording_fixture.cpp` | Tests that HostRecordingFixture records on the host sink of an engine, runs the bodies and names a failed task |
| `test_recording_fixture.cpp` | Tests that RecordingFixture forwards to its RecordingGraph and asserts on a run |
| `test_description_keeping_sink.cpp` | Tests that DescriptionKeepingSink keeps each recorded task and its cost in order and states splits as built |
