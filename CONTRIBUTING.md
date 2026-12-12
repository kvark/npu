Rules:
- everything flows into the library from its descriptors, like `SessionDesc`: it reads no environment, and clients (examples, tests, Meganeura) translate variables they care about into descriptors
- minimize enums and tests
- code of the devices is generated in Rust when a session is made: no binaries or kernels built ahead, no vendor runtime or compiler
- data flows top to bottom: decide from the inputs, never by parsing generated text or matching names

Style:
- self-descripting code >> comment towers
- single `use` per crate, prefer 1-level references `like foo::Bar` in the code, no wildcards
- don't mutate an argument and return a result from a function at the same time
- don't rely on Rust's `match` sugar, match exact types and use `ref` in patterns
