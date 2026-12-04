# Dataset Pipeline Statistics Report

## Core Counts (Measured On Disk)

| Metric | Count |
|---|---:|
| Raw imported rows | 10896 |
| Unique usable rows | 9825 |
| License-approved rows | 9825 |
| Cleaned rows | 9825 |
| Human-authored rows | 9797 |
| Synthetic rows | 28 |
| Human-reviewed rows | 0 |
| Gold-standard rows | 0 |
| Rejected / quarantined rows | 1099 |

**Progress toward 100,000 planning target:** `9825 / 100,000` (`9.82%`).

## Breakdown by Source Dataset

- `hinglish_top_human`: **9797** rows
- `project_synthetic_v1`: **28** rows

## Split Counts

- `train`: **7861** rows
- `validation`: **982** rows
- `test`: **982** rows

## Quarantine / Rejection Reasons

- `exact_duplicate`: **1037**
- `near_duplicate`: **48**
- `excessive_all_caps_target`: **11**
- `identical_long_source_target`: **2**
- `mojibake_detected`: **1**

## Representative Samples

### `hinglish_top_human`
- **EN:** `Set workout timer for 25 minutes.` → **hi-Latn:** `25 minutes ke liye workout timer lagaye` (`type=human`, `context=query`, `split=train`)
- **EN:** `set my alarm for 6 am each sat` → **hi-Latn:** `har sat 6 am ke liye alarm set kare` (`type=human`, `context=query`, `split=train`)
- **EN:** `How long is my ride from Wisconsin to washington` → **hi-Latn:** `Meri Wisconsin se washington tak ki ride kitni lambi hai` (`type=human`, `context=query`, `split=train`)
- **EN:** `brief me with traffic today` → **hi-Latn:** `mujhe aaj traffic ke bare me batayen` (`type=human`, `context=query`, `split=train`)
- **EN:** `Send Joe a message` → **hi-Latn:** `Joe ko message bheje` (`type=human`, `context=query`, `split=train`)

### `project_synthetic_v1`
- **EN:** `Oh great, another brilliant plan from you.` → **hi-Latn:** `Waah, ek aur brilliant plan tumhari taraf se.` (`type=synthetic`, `context=dialogue`, `split=train`)
- **EN:** `Stop making excuses and tell me the truth.` → **hi-Latn:** `Bahane banana band karo aur sach batao.` (`type=synthetic`, `context=subtitle`, `split=train`)
- **EN:** `No way!` → **hi-Latn:** `No way!` (`type=synthetic`, `context=dialogue`, `split=train`)
- **EN:** `Please review the report before the evening meeting.` → **hi-Latn:** `Please shaam ki meeting se pehle report review kar lijiye.` (`type=synthetic`, `context=dialogue`, `split=train`)
- **EN:** `Seriously?` → **hi-Latn:** `Seriously?` (`type=synthetic`, `context=dialogue`, `split=train`)

## Actual Disk Usage (`data/`)

- `raw`: `3,168,361` bytes (3094.1 KiB)
- `processed`: `46,930,570` bytes (45830.6 KiB)
- `synthetic`: `27,279` bytes (26.6 KiB)
- `gold`: `0` bytes (0.0 KiB)
- `rejected`: `1,150,204` bytes (1123.2 KiB)
- `manifests`: `2,981` bytes (2.9 KiB)
- `total_bytes`: `51,279,395` bytes (50077.5 KiB)
