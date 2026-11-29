# qcinspect: visual quality inspection service

A self-hosted microservice that inspects images of manufactured parts with classical OpenCV checks
(part detection, dimensional measurement against tolerances, surface defects, missing features) and
returns PASS/FAIL with measured values per check. See [docs/SPEC.md](docs/SPEC.md).
