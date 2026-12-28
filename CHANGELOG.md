# Changelog

## [0.1.10](https://github.com/UNEP-IMEO-MARS/marshsi/compare/v0.1.9...v0.1.10) (2026-12-28)


### Bug Fixes

* **vetting:** skip polygons left with no radiance pairs ([1869d64](https://github.com/UNEP-IMEO-MARS/marshsi/commit/1869d64a538022b989f3d2cd1759dde69f3c4bfa))
* **vetting:** skip polygons left with no radiance pairs ([1e03b51](https://github.com/UNEP-IMEO-MARS/marshsi/commit/1e03b513ec5b14ae1a27b0c3f24f8820c6796d11))

## [0.1.9](https://github.com/UNEP-IMEO-MARS/marshsi/compare/v0.1.8...v0.1.9) (2026-12-15)


### Bug Fixes

* **vetting:** keep float64 pixel pairing for PRISMA and EnMAP ([ec32ecd](https://github.com/UNEP-IMEO-MARS/marshsi/commit/ec32ecdcf2c42a3aa35a116302459330684f2479))
* **vetting:** keep PRISMA radiance in float64 ([c313ab2](https://github.com/UNEP-IMEO-MARS/marshsi/commit/c313ab2d7473445f8ebea2a98fbd1ab7ec32fa9b))


### Performance Improvements

* **vetting:** compute the masks once per call ([0994830](https://github.com/UNEP-IMEO-MARS/marshsi/commit/099483032000c91e6aae52c3e0ab667bf4dd7196))
* **vetting:** float32 radiance with in-place fill replacement ([5aea203](https://github.com/UNEP-IMEO-MARS/marshsi/commit/5aea203d985185494a8f9da2c07547b64184bffa))

## [0.1.8](https://github.com/UNEP-IMEO-MARS/marshsi/compare/v0.1.7...v0.1.8) (2026-10-01)


### Bug Fixes

* **emit:** select the L2A mask flags by label for EMIT v002 readiness ([#16](https://github.com/UNEP-IMEO-MARS/marshsi/issues/16)) ([f8cc19a](https://github.com/UNEP-IMEO-MARS/marshsi/commit/f8cc19a4966b53741962c7f73c10eba92c11165f))


### Documentation

* **emit:** show the EMIT example on both v001 and v002 ([#18](https://github.com/UNEP-IMEO-MARS/marshsi/issues/18)) ([3759307](https://github.com/UNEP-IMEO-MARS/marshsi/commit/37593076020a85957c727efdadba1dde6f345916))

## [0.1.7](https://github.com/UNEP-IMEO-MARS/marshsi/compare/v0.1.6...v0.1.7) (2026-07-13)


### Bug Fixes

* remove internal references and add leak-prevention guardrails ([40e959f](https://github.com/UNEP-IMEO-MARS/marshsi/commit/40e959f3e02fd07628cf7611fa8bc8d897559f29))

## [0.1.6](https://github.com/UNEP-IMEO-MARS/marshsi/compare/v0.1.5...v0.1.6) (2026-06-08)


### Bug Fixes

* **emit:** exclude non-finite radiance pixels from mag1c covariance ([91b0e66](https://github.com/UNEP-IMEO-MARS/marshsi/commit/91b0e667608118885a68ba1642e34df1b3790c90))
* mag1c NaN and tests ([69c0919](https://github.com/UNEP-IMEO-MARS/marshsi/commit/69c0919650852524417046603da8f5a6f04dccf1))

## [0.1.5](https://github.com/UNEP-IMEO-MARS/marshsi/compare/v0.1.4...v0.1.5) (2026-05-26)


### Bug Fixes

* **plume_vetting:** make mask contract explicit and defend against de… ([6df01cf](https://github.com/UNEP-IMEO-MARS/marshsi/commit/6df01cff561b3bd87aa785f39d3d5f9fe609ae78))
* **plume_vetting:** make mask contract explicit and defend against degenerate radiance rows ([08a1ddd](https://github.com/UNEP-IMEO-MARS/marshsi/commit/08a1ddd9cb4e4ff17169663261c2718d962e44a2))

## [0.1.4](https://github.com/UNEP-IMEO-MARS/marshsi/compare/v0.1.3...v0.1.4) (2026-05-06)


### Features

* Plume vetting for EMIT, PRISMA and EnMAP ([1cdeabb](https://github.com/UNEP-IMEO-MARS/marshsi/commit/1cdeabb4ed7bce11dc2871f43557810714551adf))

## [0.1.3](https://github.com/UNEP-IMEO-MARS/marshsi/compare/v0.1.2...v0.1.3) (2026-04-30)


### Documentation

* add MARS logo to site header and browser favicon ([7dfc18a](https://github.com/UNEP-IMEO-MARS/marshsi/commit/7dfc18af9a546c4c247c1f8e53bd797eedb1b6ca))
* add MARS logo to site header and browser favicon ([97f713d](https://github.com/UNEP-IMEO-MARS/marshsi/commit/97f713dee6392ae644436452d864cd93ade50211))

## [0.1.2](https://github.com/UNEP-IMEO-MARS/marshsi/compare/v0.1.1...v0.1.2) (2026-04-14)


### Features

* updated notebooks and docs ([df8a62e](https://github.com/UNEP-IMEO-MARS/marshsi/commit/df8a62e665b3edc7adeaf1273f01ff4ad421b6b2))

## [0.1.1](https://github.com/UNEP-IMEO-MARS/marshsi/compare/v0.1.0...v0.1.1) (2026-03-24)


### Features

* updated code added docs and tests ([c8f1d88](https://github.com/UNEP-IMEO-MARS/marshsi/commit/c8f1d88ef2c7d99e90593015c3c1b1b0b7ad242d))
