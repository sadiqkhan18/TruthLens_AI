# Real-world test protocol — images

## Purpose
Instructor requirement: test the classifier on genuine phone-captured photos and independently
verified AI-generated images. These files stay outside train/val/test forever. Ground truth comes
from how each file was created, never from a model's prediction. Results are reported separately
from benchmark results.

## Folders
- D:\truthlens_data\real_world_tests\images\real\   phone photos (label real)
- D:\truthlens_data\real_world_tests\images\ai\     AI-generated images (label ai)
- Ground truth CSV (created by script after the photos are in place):
  D:\truthlens_data\real_world_tests\images\ground_truth_images.csv

## Real photos: target 40-50
Cover these conditions; every combination does not need to appear, but each condition must:
- Lighting: outdoor day, outdoor evening, indoor day (window light), indoor night (lamp)
- Distance: close (under ~30 cm), mid (1-2 m), far (over 3 m)
- Background: simple (wall, table), busy (street, crowded shelf)
- Motion: still, slight shake, moving subject
- Subjects: objects, people, food/drink, rooms, nature, screens or documents
Keep every photo, including blurry or ugly ones. Failures are data.
Transfer originals by cable or cloud in original quality. Messaging apps recompress images;
if any photo arrives that way, mark it in `notes` (recompression is a test condition, not a flaw).

## AI images: target 30-40
- Use at least 2 different generators. Free options change often; pick ones available to you now.
- Record the tool name and the exact prompt for every image in the CSV.
- Download at the highest quality offered and keep the original file.
- Do NOT use anything from Tiny-GenImage or any dataset used in training.

## Ground truth rules
- Phone photos are REAL, even if they look artificial. AI images are AI, even if photorealistic.
- Labels never come from any model output.
- Files are never moved between folders after scoring, and originals stay untouched.

## CSV columns (the script will create the file with filenames prefilled)
sample_id (RWI-001...), folder (real|ai), filename, label, subject, lighting, distance,
background, motion, source, date_captured, notes
- lighting: outdoor_day | outdoor_evening | indoor_day | indoor_night
- distance: close | mid | far
- background: simple | busy
- motion: still | shake | moving
- source: e.g. "phone <model>" or "Bing Image Creator; prompt: <text>"

## Reporting
Same metrics as the benchmark (accuracy, precision, recall, F1, confusion matrix), reported in a
separate table, plus FP/FN log entries for wrong predictions.
## Status (added after execution)
- Real photos: 66 verified originals (manifest tier A, iPhone EXIF) kept; WhatsApp,
  edited, screenshot, other-device and unknown-origin files excluded.
- AI images: 27 collected, 24 kept (1 screenshot, 2 UI mockups excluded). Below the
  30-40 target; recorded as a limitation in the report.
- Generators: author reports ChatGPT; 10 files carry Gemini-style names. Tool per
  file is still to be confirmed in the ground-truth CSV.
- Ground-truth CSV actually used: ground_truth_phone_image.csv (not
  ground_truth_images.csv), with columns sample_id, original_file, label, source,
  tool, notes.
- Per-photo condition tags (lighting/distance/background/motion) were NOT recorded.
  EXIF capture dates/times give partial evidence of condition variety.
- Results and limitations: reports/real_world_image_report.md