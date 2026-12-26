# Plan: fastener inspection for IMT Faridabad manufacturers

Last updated 26 December 2026.

**Goal:** a bench station that measures a screw, bolt or nut from a photo, says pass or fail
with the measured value, and sends anything uncertain to a person.

## Where we are

| Check | State | Evidence |
| --- | --- | --- |
| Size (length, head, shank, pitch) | Works in simulation | Table below. No real calibrated camera yet |
| Bent shank | Works in simulation | 80 of 80 bolts bent 1.5° or 3° caught |
| Nut width, hole size, off-centre hole | Works in simulation | Unit tests only |
| Bad screw heads (M2 photos) | Trained, **meets one of two targets** | 98.6% caught, 7.0% of good flagged, on real photos |
| Cracks, scratches, dents by name | **Not working** | The M2 photos only say good or bad |
| Heatmap (PatchCore) | Prototype only | Flagged 6 of 21 good MVTec screws; the data cannot be used commercially |
| Defect naming (llava-phi3) | Removed 26 December | 0 of 32 correct |

### Measured on simulated bolts

`python -m benchmarks.run`: M6, M8, M10 and M12 × 40 mm, ISO 4017 grade A, backlit.

| Camera detail | Good bolts passed / to a person / wrongly failed | Bad bolts passed | Worst size error |
| --- | --- | --- | --- |
| 0.05 mm per pixel | 52 / 48 / 0 of 100 | 0 of 280 | 0.075 mm |
| 0.025 mm per pixel | 97 / 3 / 0 of 100 | 0 of 280 | 0.032 mm |

"Good" here means a steady machine (Cp 1.33, centred). If good parts are spread over the whole
tolerance band, 57 of 100 go to a person even at 0.025 mm. The bad bolts were only 0.1 to 0.5 mm
out, had the wrong pitch, or were bent.

**These are simulated images. Do not quote them to a customer as product accuracy.** They show
that the software is not the limit. Lens distortion, dirt, plating and tilt are not included.

### Measured on real photos: M2 screw heads

Five networks, each trained on 1,600 of the 2,000 Train photos and averaged. Limits come from
scoring every Train photo with the one network that had not seen it.

| 536 test photos | Passed | To a person | Failed |
| --- | --- | --- | --- |
| 279 bad | **4** | 8 | 267 |
| 257 good | 239 | 11 | 7 |

| | Bad caught (target 98%) | Good flagged (limit 5%) |
| --- | --- | --- |
| First version, one network | 96.4% | 3.1% |
| **Current version, five networks** | **98.6%** (likely range 96.4 to 99.4) | **7.0%** (likely range 4.5 to 10.8) |
| Expected from Train photos | 99.1% | 4.5% |

What to know before quoting this:
- **The gain is mostly a stricter limit, not a sharper model.** The ability to separate good from
  bad barely moved (AUROC 0.9933 to 0.9937). More misses caught, more good parts flagged.
- **These test photos are used up.** They have now scored three versions. Do not tune against
  them again. The next honest test needs new photos.
- **It is one tiny screw type on one camera.** It says nothing yet about M8 bolts.
- **Brightness does much of the work.** Many bad heads are simply darker. A rule using only average
  brightness catches 95.0% and flags 4.7% of good ones.
- **The background gives hints.** With the head hidden, a model still scored 0.78 (0.5 is chance),
  so good and bad photos were probably taken in different conditions. The background is blacked out.
- **The remaining misses look normal to the eye.** The labels may depend on something these photos
  do not show, so better light and resolution should help more than a bigger model.
- Tried and dropped: flagging loose chips beside the head. The model already caught every such photo.

## Decisions

1. **Sell a bench checking station first, not a sorting machine.** Indian companies already list
   fastener sorters at about ₹11–25 lakh, some doing 350 parts a minute. We cannot beat those on
   speed. We can serve a shop that checks samples by hand with a vernier and paper.
2. **Use a backlight.** An ordinary top-lit photo of a real bolt hid part of the thread in glare
   and gave a shank about a third too narrow. The software now refuses such photos.
3. **Size by measurement, surface defects by AI.** ISO sizes are published, so no training is
   needed. Every rejection reads like "shank_length 41.2 mm > max 40.5".
4. **A person decides close calls.** Anything unmeasurable or within the measuring error of a
   limit goes to review. It never passes by itself.
5. **No MVTec data in the product.** Its licence is CC BY-NC-SA: no commercial use. That covers
   the current PatchCore models, so they must be retrained on other data.

## Data

| Dataset | Use | Licence | State |
| --- | --- | --- | --- |
| [M2 screw defects](https://data.mendeley.com/datasets/2y6mcsyrpy/2), 5,536 OK/NG photos | First surface-defect model | CC BY 4.0, credit needed | Heads done. `BODY.rar` (threads, 2.9 GB) not downloaded |
| [SDNET 2025 bolts and nuts](https://data.mendeley.com/datasets/cxnj6cp4rb/1), 826 photos | Low priority: installed bolts on structures | CC BY 4.0 | Not downloaded |
| Our own parts from one factory | Everything that matters | Ours, by written agreement | **Biggest gap** |
| MVTec AD | None | Non-commercial | Remove from the product |

M2 photos show one tiny screw type, labelled only OK or NG. They can prove the method. They
cannot prove crack detection on an M8 bolt.

## Steps

Each step has a gate. Do not start the next until it passes.

### 1. Surface defects on real photos
- [x] Download `HEAD.rar`, train on the Train folders, score the Test folders
- [x] Remove the llava-phi3 stage
- [x] Improve the head model using Train photos only (five networks averaged)
- [ ] Download `BODY.rar` and train on threads (needs about 8 GB free)

**Gate:** at least 98% of NG caught with under 5% of OK flagged, on the Test folders.
Heads: caught 98.6% (met), flagged 7.0% (**not met**).

### 2. Prove size on a real camera
- [ ] Borrow or buy: camera giving 0.025 mm per pixel or better (60 mm view needs 2,400 pixels),
      low-distortion or telecentric lens, LED backlight panel, V-block
- [ ] Calibrate with a certified gauge pin
- [ ] Measure 30 bolts three times each, and with a micrometer
- [ ] Set `geometry.uncertainty` from that result

The V-block matters: a bolt lying flat tilts on its head. By geometry, an M8 × 16 tilts about 9°
and reads about 0.2 mm short, against a tolerance of ±0.35 mm.

**Gate:** camera and micrometer agree within 0.05 mm on all 30 bolts.

### 3. One factory, for free
- [x] Demo screen for the visits: `python -m demo.server`. Its bolts and nuts are simulated, and it
      has not yet been tried on a real photo of a bolt on a light panel
- [ ] Try it on real bolts before the first visit. With our cautious 0.1 mm margin, an M8 diameter
      (allowed band 0.21 mm) will nearly always go to a person until the gauge test in step 2
- [ ] Visit 10 makers. Ask how they check parts, what a customer return costs, and which defects come back
- [ ] Get one to lend 200 good and 50 rejected parts, with written permission to use the photos
- [ ] Run beside their own inspector without changing their decision

**Gate:** over 500 parts, we miss none their inspector rejects, and under 5% of good parts are flagged.

### 4. Sell
- [ ] Price from what step 3 shows they lose today
- [ ] Batch report as PDF: part number, measured values, pass or fail

**Gate:** one factory pays.

### 5. Automatic feeding
Only if a paying customer asks for speed. Partnering with an existing sorter maker may beat
building one.

## Who to talk to first

Found in listings. None confirmed as being inside IMT, so check before visiting.
- PMT Precision Fasteners, Om Fasteners, Singhal Industrial Screws (Old Faridabad), Sterling Tools
- Faridabad IMT Industries Association, Plot 282, Sector 68, IMT Faridabad: ask for a member list

A government Quality Control Order makes the BIS mark compulsory for many bolts and nuts (IS 1363
and IS 1364). It could be a reason to buy inspection records. Dates and small-business exemptions
differ by size of firm and changed in 2026, so check with BIS before using it in a pitch.

## Known gaps

- Thread and length limits in `geometry/standards.py` come from formulas, not from the standard
  itself. Buy IS 1364 or use the customer's drawing before judging real parts.
- Only M5, M6, M8, M10, M12 and M16 coarse, uncoated. Plated parts need different limits.
- Nut height, internal threads and hardness cannot be seen in these photos.
- The SAM2 pipeline has not been run on this machine since these changes.
- When SAM2 supplies the outline, the lighting check is not applied. Use the backlit path for size.

## Sources

[MVTec AD licence](https://www.mvtec.com/company/research/datasets/mvtec-ad) ·
[sorter listing 1](https://m.indiamart.com/sensovisionsystems) ·
[sorter listing 2](https://m.indiamart.com/simantainspectionsystems/inspection-system.html) ·
[sorter listing 3](https://m.indiamart.com/varadautomation-robotics/inspection-system.html) ·
[ISO 4017 sizes](https://www.fasteners.eu/standards/ISO/4017/) ·
[ISO 4032 sizes](https://www.fasteners.eu/standards/ISO/4032/) ·
[telecentric lenses](https://opto-e.com/resources/telecentric-lenses-tutorial) ·
[BIS order, July 2024](https://elplaw.in/leadership/bis-update-compulsory-use-of-standard-mark-for-bolts-nuts-and-fasteners/) ·
[IMT association](https://www.tofler.in/faridabad-imt-industries-association/company/U91900HR2014NPL053501)
