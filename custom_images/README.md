# Internet test images (Phase 5)

This folder holds the 24 images used in Phase 5, downloaded from Wikimedia
Commons (authors, licenses and links in `CREDITS.md`):

- 22 images of CIFAR-10 classes, at least two per class. Most are ordinary
  photographs; some are deliberately hard cases: a cartoon cat, a painted dog,
  a painted horse, a horse that is small in the frame, a very wide car photo
  and a black-and-white airplane.
- 2 `other_` images that show no CIFAR-10 class (a portrait drawing and a city
  skyline), to show that the models must always pick one of the 10 classes.

## File names

The true class is read from the file name, before the first underscore:

| File name | Meaning |
|---|---|
| `cat_01.jpg`, `truck_02.jpg` | labeled with a CIFAR-10 class |
| `other_skyscrapers.jpg` | not a CIFAR-10 class (out of distribution) |

Valid class names: airplane, automobile, bird, cat, deer, dog, frog, horse,
ship, truck. To test more images, add files that follow this convention
(`.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp` or `.gif`) and re-run Phase 5 of the
notebook.

Every image is converted to RGB, center-cropped to a square, resized to 32x32
and normalized with the saved training mean/std, exactly like CIFAR-10.
