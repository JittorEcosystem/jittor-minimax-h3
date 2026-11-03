# Validation

Host contracts for this checkout are in `docs/testing.md`; device claims require real execution to fill in.

| id | task | state |
| --- | --- | --- |
| `unit-tests` | Host contracts (pins / environment / launcher flags / client protocol) | verified |
| `serve-tp4-fl2va` | 4-GPU `fl2va` serve and one 512x512 request | unverified |
| `serve-tp1-offload` | Single GPU with the text-encoder offload | unverified |
| `ref2va` | `ref2va` reference request (needs the Ref2VA partition) | unverified |
