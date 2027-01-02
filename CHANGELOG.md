# changelog

what changes for people who use badcad. add a line under "unreleased" as each change lands. a release
renames that section to its version and date, and uses it as its notes

## unreleased

## 0.2.3 - 2027-01-01

fillets and chamfers were rebuilt, and some parts need a small change when you upgrade

### changed

- **fillets and chamfers that don't fit, or that overlap, now raise a `FilletError`.** before, they were trimmed
  without a word. for a size that doesn't fit, the error says where and about how large it can be
- chamfers go round inside corners, such as the rim of a pocket, at an even distance. for the old shape, where the
  flats run on until they meet, use `chamfer(..., join_type='miter')`. `miter_limit` keeps the sharpest corners round
- with the manifold engine, a fillet on a round face follows its flats, so it takes slightly less than its radius
- `badcad[all]` now also installs the opencascade engine and pytest

### added

- `Scene`, `Material` and `Animation` export GLB files with named parts, colors, cameras, lights and animation clips
- chamfers of different sizes can go round an inside corner
- an agent skill and plugin, in `plugin/`

### fixed

- a radius of 0 counts as 0, so `conic(r2=0)` has a point
- with the opencascade engine:
  - `loft()` between outlines with different numbers of edges, such as a square and a circle, gave a broken solid
  - a union or cut that loses a solid is now an error
  - STEP files no longer have the seams that booleans leave on faces
  - STEP files no longer leave out a part that also has moved copies

## 0.2.2 - 2026-12-31

the first release on PyPI
