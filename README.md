# Shahnameh — Zagros mountainside scene

A Blender scene built from a reference photo of an oak-covered mountainside, with a
cleared trail, a galloping horse that follows it, and a camera move that circles the
horse from back to front.

| Reference photo | Scene, from the matching camera |
| --- | --- |
| ![Reference photo](assets/image.png) | ![Render from Camera_PhotoMatch](renders/preview_photo_match.png) |

These two images are plain renders; the painterly versions are further down.

## Files

| Path | What it is |
| --- | --- |
| `shahnameh_landscape.blend` | The scene. Needs Blender 5.3 or newer. Not stored in git: generate it with the script (see Building the scene). |
| `scripts/build_landscape.py` | Generates the whole scene from scratch. |
| `assets/image.png` | The reference photo. |
| `assets/kloofendal_48d_partly_cloudy_4k.exr` | The sky and sunlight (22 MB). |
| `assets/Horse.glb` | The horse: a low-poly, vertex-coloured mesh with a 1.5 s gallop stored as shape keys. |
| `renders/` | Preview stills. The `painterly_*.png` files went through the Kuwahara filter; the rest are plain. |

## The horse

The build script imports `assets/Horse.glb` as the object `Horse`, scales it from
centimetres to metres (`HORSE_SCALE`, about 1.8 m to the ears) and parents it to
`HorseRider_Anchor`, facing −Y. Its gallop repeats for the whole ride. There is no
rider: to add one, place it at the world origin facing −Y and parent it to the anchor.

The gallop and the travel speed are set separately, so the hooves are not matched to
the ground and may appear to slide.

The anchor travels along `RiderPath`, a 90 m curve that sits on the trail, over frames
1–480 at 24 fps. That is about 4.5 m/s, a trot. To change the speed, move the two
keyframes on the anchor's Follow Path constraint (`Offset Factor`), or change the
scene's end frame and the last keyframe together.

The trail is about 4.6 m wide and is kept free of rocks, trees and grass.

## Sky and light

The sky, clouds and sunlight all come from one HDRI,
`assets/kloofendal_48d_partly_cloudy_4k.exr`
([Kloofendal 48d Partly Cloudy](https://polyhaven.com/a/kloofendal_48d_partly_cloudy)
from Poly Haven, CC0). There is no separate sun lamp. Three settings at the top of the
build script control it:

- `SUN_HEADING` turns the sky so its sun comes from the chosen compass direction. The
  sun's height is fixed by the HDRI at 48° above the horizon.
- `HDRI_STRENGTH` sets the overall brightness.
- `HDRI_PATH` is the file. The 4k version is soft when it fills the frame; Poly Haven
  has 8k (84 MB) and 16k versions if the clouds need to be sharper.

From 5° above the horizon downwards the HDRI fades to a flat haze colour, so its own
ground and treeline do not show past the edge of the terrain.

## Cameras

All three are in the `Cameras` collection. `Camera_Orbit` is the active one.

| Camera | What it does |
| --- | --- |
| `Camera_Orbit` | Starts behind the rider, swings round the uphill side and arrives in front. |
| `Camera_PhotoMatch` | Fixed, at the photo's viewpoint (35 mm). The photo is attached as a background image; switch it on in the camera's properties to compare. |
| `Camera_Follow` | Fixed position on the hillside, turning to keep the rider in frame. |

### The orbit

![Six frames along the orbit](renders/orbit_contact_sheet.png)

- Frames 1–200: a half-turn from directly behind to directly in front, passing the
  rider's right side so the gorge and the far peak sit behind them in the side view.
- Frames 200–480: the camera leads from the front and eases in from 6.5 m to 5.8 m.

The move is driven by `Orbit_Pivot`, an empty parented to the anchor, so it stays
locked to the horse wherever the anchor goes. To adjust it:

- Timing or direction: the Z-rotation keyframes on `Orbit_Pivot` (0° is behind, 180° is in front).
- Distance and height: the location keyframes on `Camera_Orbit` (Y is distance, Z is height).

The half-turn ends at frame 200 on purpose. A side pass later in the ride would take
the camera through the large foreground oak.

## Painterly look

![Painterly render from Camera_PhotoMatch](renders/painterly_photo_match.png)

![Painterly render from Camera_Orbit, frame 100](renders/painterly_orbit_100.png)

The scene's compositor passes every render through a Kuwahara node set to
Anisotropic, which flattens detail into brush-like dabs that follow the edges in the
image. It is switched on in the saved file, so renders come out painterly by default.

- For a plain render, mute the `Painterly_Kuwahara` node in the compositor, or turn
  off Compositing under Output Properties > Post Processing.
- `Size` on the node sets the brush width in pixels (7 at full resolution). It does
  not scale with the render size, so lower it when rendering smaller.
- The filter runs on each frame separately. The stills hold up well, but the dabs may
  shimmer in an animation; that has not been tested.

## Building the scene

The `.blend` is not in the repository (it is about 69 MB), so after cloning you need
to generate it. The build is seeded and produces the same scene each time.

With Blender 5.3 or newer installed:

```sh
blender -b -P scripts/build_landscape.py
```

Without Blender, using its Python module (`bpy` 5.3 was installed under Python 3.13
for this project):

```sh
python -m venv .venv
.venv/bin/pip install bpy numpy
.venv/bin/python scripts/build_landscape.py
```

Either way the result is `shahnameh_landscape.blend` in the project root. The build
also prints a check of the orbit: whether anything blocks the rider from view and
whether the camera comes close to an obstacle or the ground.

To re-render the stills in `renders/` as well, add flags. They add several minutes.

| Flag | Renders |
| --- | --- |
| `--preview` | The plain stills: `preview_*.png` and `orbit_*.png`. |
| `--painterly` | The two `painterly_*.png` stills. |

With Blender, put the flags after a `--`, for example
`blender -b -P scripts/build_landscape.py -- --preview --painterly`.
`orbit_contact_sheet.png` was assembled separately and is not produced by the script.

The script overwrites `shahnameh_landscape.blend`, and git has no copy of it. Anything
added by hand in Blender is lost on a rebuild. Once you
start editing, save your work under a different file name or stop rebuilding.

Layout is in metres with Z up. The photo camera sits near the origin looking along
+Y, and the trail runs left to right in front of it.

## Limits

- The look is stylised and procedural. Apart from the sky there are no image textures, and the ground
  and cliffs are plain up close.
- The render engine is set to Cycles. EEVEE has not been tested.
- The scene has only been checked through headless renders, not opened in the
  Blender interface.
