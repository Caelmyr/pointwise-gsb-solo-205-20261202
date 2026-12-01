# SnowSection

SnowSection is a local workbench for photographs of a marked snow-block section. It measures visible optical boundaries in a calibrated pixel grid, retains independent detector masks, and links the evidence used for each finding. NS-01 is a procedural synthetic study block. Its four images represent separate exposures under transmitted and low-angle light before and after a simulated settling step.

## Run

Run `./start.sh` and open [SnowSection](http://127.0.0.1:8428/). Compose listens on loopback and keeps data in the `profile-library` volume. Set `SNOWSECTION_WEB_PORT` to choose another port. `docker compose stop` stops the service and retains its measurements. The locked Python 3.11 dependencies can come from a compatible local `.wheelhouse/` or PyPI.

For an equivalent local Python launch, install `requirements.lock` and run `SNOWSECTION_BIND=127.0.0.1 python3 -m snowsection.web`. Set `SNOWSECTION_DATA` to a writable library folder. Direct launch defaults to port 8080.

## Inspect a section

1. Select **Open sample profile**. Switch between transmitted and raking frames and open **Measured support** to see the actual independently masked regions. **Original file** downloads the exact input photo.
2. **Layer boundary stations** measures the elevation of a contrast step in a selected band. Depth is in millimetres down from the marked datum row. The exercise uses a 0.24 mm pixel and one region around a visible upper boundary.
3. **Thin layer thickness** seeks two opposite-facing optical flanks in the same original column and keeps gaps visible. **Paired ice-lens cues** distinguishes feature agreement, disagreement, and absent support from two lights at one stage.
4. In a **raking** view, **Projected grain footprints** reports individually resolved local contrast footprints and calibrated apparent size. **Layer grain coverage grid** measures usable local contrast per calibrated square and withholds low-support cells.
5. Use **Paired section coverage** to see holes in a registered pair. **Relative layer displacement** follows one contrast boundary between the two same-light stages and removes the stated camera offset. **Before / after settling comparison** measures comparable image colour and luminance changes in the shared measured region.
6. Use **Repeat scan registration** with shared markers to check camera alignment. **Section scale cross-check** uses a photographed known-length mark. **Measured section distance**, source point readings, image quality and texture tools provide separate optical checks.
7. **Three-photograph rail strip** joins three same-scale, translation-aligned profile photographs into one long rail. Enter each seam's displacement candidates (from the repeated bands) and the ruler-measured end-to-end span. The solver enumerates every joint candidate combination and keeps only layouts where all three frames together reproduce the measured span; it never forces one locally plausible shift per seam. Each rail pixel keeps an exact original-image marker only when every retained layout maps it to one supported source pixel. Competing origins are reported as ambiguous candidates and unsupported source pixels as missing evidence; mixed pixels are never written into a precise marker. The saved finding offers a committed measured strip (unlocated middle intervals withheld) and a retake guide showing the full candidate range. Clicking the base image traces a rail position back to its source photograph and source column, and a station can be re-checked after a new end-span measurement while the previous layout and candidates remain stored.
8. Save a finding and reopen it. Read the actual measurements and available layers, confirm evidence or request a retake, reproduce it from its cited source, and download a measured table or image. **Exchange** creates a field sheet or evidence ZIP, checks a received ZIP and restores it to a separate survey when the original sources are present.

## Inputs and measurement scope

- Single-frame 8-bit PNG, TIFF, JPEG or WebP. Transparency excludes partially observed pixels. An optional monochrome support mask is in the detector grid after applying EXIF orientation. A photo or mask is at most 18 MiB. Each axis must be 8–1024 pixels and the detector has at most 750,000 pixels.
- Original bytes and support masks survive exchange. Measurements use zero-based pixel centres in the decoded detector plane. The interface uses a reference picture's original grid for repeated observations.
- A survey supports up to 36 photographs and 96 findings. Evidence ZIP operations accept up to 24 selected findings within their byte and archive-member limits.
- Grain size is projected footprint, and a visible lens cue is an optical observation. Snow hardness, snow water equivalent and field stability require independent measurements.
- For domain terminology, see the [IACS International Classification for Seasonal Snow on the Ground](https://cryosphericsciences.org/publications/snow-classification/).
