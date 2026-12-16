# คู่มือเริ่มต้นใช้งาน DQN LunarLander

ใช้ Terminal บน macOS หรือ PyCharm จากโฟลเดอร์ที่มี `main.py` และ `pyproject.toml` ทุกครั้งที่เปิด Terminal ใหม่ ให้เข้าโฟลเดอร์โปรเจกต์ก่อน

```sh
cd "$HOME/Desktop/dqn-lunar-lander"
```

## เริ่มเทรนพร้อม Live Viewer และ TensorBoard ในคำสั่งเดียว

```sh
uv run poe start
```

ใช้ `uv run main.py start` ได้เช่นกัน ระบบเริ่ม run ใหม่ตาม YAML ปัจจุบัน เปิด Live Viewer ของ run นี้และ TensorBoard ของทุก run ในโฟลเดอร์เดียวกันในสองแท็บ ดู URL ใน Terminal หากพอร์ต 8765 หรือ 6006 ไม่ว่าง ระบบจะเลือกพอร์ตอื่นให้ หากเบราว์เซอร์ไม่เปิด ให้กด URL ที่แสดง

Viewer จะรอ checkpoint แรก ปกติที่ episode 50 แล้วโหลดน้ำหนักใหม่ระหว่างเที่ยว ทั้งสองบริการปิดเมื่อเทรนจบหรือกด Ctrl+C หากต้องการดูผลต่อหลังเทรนจบ ใช้คำสั่ง watch และ tensorboard แยกด้านล่าง

| คำสั่ง | ใช้งาน |
|---|---|
| `uv run poe start --max-episodes 100` | ทดลองสั้น |
| `uv run poe start --no-browser` | เปิดบริการและพิมพ์ URL โดยไม่เปิดแท็บ |
| `uv run poe start --precision` | เริ่มเทรนด้วย config ปัจจุบันและเปิด Precision |
| `uv run poe start --resume "$RUN" --config-dir "$RUN/configs"` | เทรนต่อพร้อมดูสด หลังตั้งตัวแปร RUN |

## ดูโมเดลที่บันทึกไว้แล้ว

กำหนด `$RUN` เป็นโฟลเดอร์ run ที่มีอยู่จริงก่อนใช้งานตัวอย่างด้านล่าง

ถ้า [Live Viewer](http://127.0.0.1:8765) และ [TensorBoard](http://localhost:6006) เปิดอยู่ เข้าเว็บได้เลย ถ้ายังไม่ได้เปิด ให้รันคนละ Terminal

```sh
RUN=experiments/your-run-id
uv run poe watch --web --run-dir "$RUN" --checkpoint best
```

```sh
uv run poe tensorboard
```

`experiments/` อยู่ใน .gitignore ถ้าเพิ่ง clone จาก GitHub ให้เทรนก่อนหรือคัดลอกโฟลเดอร์ run ทั้งชุดจากเครื่องเดิม ตรวจรายการด้วย `ls experiments` ไฟล์ best.pt อย่างเดียวไม่พอสำหรับ Viewer

## ติดตั้งและตรวจระบบ

ต้องมี uv และ Python 3.12 ใช้ `uv python install 3.12` ถ้ายังไม่มี

| คำสั่ง | ใช้ทำอะไร |
|---|---|
| `uv sync --locked` | ติดตั้ง dependencies ตาม uv.lock รวม Poe |
| `uv run main.py` | ดูคำสั่งแอปทั้งหมด |
| `uv run poe --help` | ดูรายการ Poe tasks |
| `uv run main.py train --help` | ดู options ของคำสั่ง เปลี่ยน train เป็นคำสั่งอื่นได้ |
| `uv run poe config` | ตรวจ YAML ทั้ง 6 ไฟล์และขนาด DQN |
| `uv run poe environment` | ตรวจการ reset และ step ผ่าน wrappers |
| `uv run poe lint` | ตรวจโค้ดด้วย Ruff |
| `uv run poe test` | รันชุดทดสอบเดิม |
| `uv run poe smoke` | ตรวจ Gymnasium, PyTorch, MP4 และ PNG |
| `uv run poe check` | รัน lint, config, environment, test และ smoke ตามลำดับ |

คำสั่งแอป `config`, `environment`, `train`, `watch`, `tensorboard`, `analyze`, `evaluate`, `report` และ `record` ใช้ได้ทั้ง `uv run poe` และ `uv run main.py` เช่น `uv run main.py watch --web` ส่วน lint, test, smoke และ check ใช้ผ่าน Poe

## เทรนและดูสดด้วย 3 Terminal

| Terminal | คำสั่ง | ผลลัพธ์ |
|---|---|---|
| 1 | `uv run poe train --run-id trial-01` | เริ่ม run ใหม่ แสดงผลทุก episode |
| 2 | `uv run poe watch --web --run-dir experiments/trial-01` | เปิด [Viewer](http://127.0.0.1:8765) หลัง Terminal 1 สร้าง run แล้ว |
| 3 | `uv run poe tensorboard` | เปิด [TensorBoard](http://localhost:6006) เลือก run ในแถบด้านข้าง |

ใช้ชื่อ run ใหม่ทุกครั้ง หรือใช้ `uv run poe train` เพื่อสร้างชื่ออัตโนมัติ Viewer จะรอ checkpoint แรก โดยค่าเริ่มต้นเซฟทุก 50 episodes และเมื่อจบการเทรน กด Ctrl+C ใน Terminal ของ Viewer หรือ TensorBoard เพื่อปิดเฉพาะบริการนั้น

### ทดลองลงตรงกลางด้วยสองขาพร้อมกัน

```sh
RUN=experiments/your-run-id
uv run poe train --config-dir "$RUN/configs" --precision
```

เริ่มเทรนใหม่จาก config ที่ระบุและเปิดโหมดความแม่นยำ วัดระยะจากกึ่งกลางโซนที่ได้รับ ±0.05 ทั้งตอนแตะครั้งแรกและหยุดนิ่ง ขาทั้งสองต้องสัมผัสพื้นใน step แรกที่แตะ ถ้าลงปลอดภัยและครบเงื่อนไขได้เพิ่ม 50 ถ้าลงในโซนแต่ไม่ครบจะหัก 50 ลงผิดโซนยังหัก 100 ตามเดิม ดู `Training/Precision_Adjustment` ใน TensorBoard และใช้ config snapshot ของ run เมื่อประเมิน

### เลือกรูปแบบการทดลอง

แก้เฉพาะสองค่าใน [reward.yaml](../configs/reward.yaml) และ [environment.yaml](../configs/environment.yaml) แล้วตรวจด้วย `uv run poe config` ก่อนเริ่ม run ใหม่ ระบบปรับจำนวน inputs ให้เอง ดู [คู่มือ config](project/config-guide.md)

| แบบ | shaping | relative_x | Inputs |
|---|---|---|---|
| Baseline | `original` | `false` | 9 |
| B | `target_relative` | `false` | 9 |
| C | `original` | `true` | 10 |
| B+C | `target_relative` | `true` | 10 |

ชื่อ run เป็นป้ายกำกับเท่านั้น เริ่มแต่ละ configuration ใน run directory แยกกัน และใช้ config snapshot ของ run นั้นเมื่อต้องการ resume หรือประเมินซ้ำ

| ตัวอย่าง | ผลลัพธ์ |
|---|---|
| `uv run poe train --max-episodes 100` | ทดลองสั้น 100 episodes ภายใต้งบ YAML |
| `uv run poe train --no-record-best` | เทรนโดยปิดการสร้างคลิป Best อัตโนมัติ |
| `uv run poe train --device cpu` | ใช้ CPU บน Mac ส่วนเครื่องที่รองรับ CUDA ใช้ `--device cuda` |
| `uv run poe train --config-dir configs --output-dir experiments` | ระบุโฟลเดอร์ config และที่เก็บ run |
| `uv run poe environment --config-dir configs` | ตรวจ environment ของ config ที่เลือก |

งบของ run ใหม่เป็นไปตาม `configs/training.yaml` และการตั้งค่า command line; ตรวจ config snapshot ทุกครั้ง คำสั่ง train จะรอให้คิวคลิป Best เสร็จก่อนออก

## Viewer และ TensorBoard

| คำสั่ง | ใช้ทำอะไร |
|---|---|
| `uv run poe watch` | เปิดหน้าต่าง Pygame จาก run ที่สร้างล่าสุด ใช้ latest.pt |
| `uv run poe watch --web` | ดูผ่านเบราว์เซอร์บนเครื่องเดียวกัน |
| `uv run poe watch --web --port 8766` | เปลี่ยนพอร์ตเป็น [8766](http://127.0.0.1:8766) |
| `uv run poe watch --checkpoint latest --speed 4 --episodes 10` | ดู 10 เที่ยวที่ความเร็ว 4 เท่า |
| `uv run poe watch --checkpoint best --speed 2` | ดูโมเดลที่ดีที่สุดจาก validation |
| `uv run main.py tensorboard --port 6007` | เปิดทุก run ที่มี event files ที่ [6007](http://localhost:6007) |
| `uv run tensorboard --logdir "$RUN/logs/tensorboard" --port 6008` | เปิด TensorBoard เฉพาะ run ที่เลือก ที่ [6008](http://localhost:6008) |

ถ้าพอร์ตถูกใช้อยู่ Viewer จะเลือกพอร์ตว่างให้อัตโนมัติ เปิด URL ที่แสดงหลังคำว่า Open ใน Terminal ของรอบนั้น ปิดเซิร์ฟเวอร์ด้วย Ctrl+C การปิดแท็บอย่างเดียวจะยังคงใช้พอร์ตอยู่

ปุ่ม Space หยุดหรือเล่นต่อ, N ข้ามเที่ยว, 1/2/4 ปรับความเร็ว, B เลือก Best, L เลือก Latest, Esc ปิด Viewer เมื่อใช้เว็บให้เปิดหน้า Viewer ค้างไว้เพื่อเล่นภาพ

Viewer ลองบินด้วยโมเดลที่บันทึกไว้และโหลดน้ำหนักใหม่ระหว่างเที่ยว ตัวเลข Safe และ Target นับเที่ยวที่ดูจบของ checkpoint ปัจจุบันเท่านั้น ใน TensorBoard ดู `Training/Reward_Per_Episode` สำหรับ reward ราย episode และ `Training/Cumulative_Reward` สำหรับผลรวมสะสม รวมถึง `Diagnostics/safe_landing_rate_pct`, `Diagnostics/target_success_rate_pct` และ `Validation/Target_Successes` ซึ่งเป็นจำนวนสำเร็จจาก 20 ครั้ง

### เล่นย้อนหลังจาก Flight history

1. เปิด `uv run poe watch --web --run-dir "$RUN"` แล้วเข้า URL ใน Terminal
2. เลือก Training เพื่อดูเที่ยวที่เทรนจริง หรือ Live previews เพื่อดูเที่ยวที่ Viewer เล่นจบ เลือก Best reward first, Worst reward first หรือ Newest first ได้ คะแนนใช้ Total Reward ต่อเที่ยวและแสดงครั้งละ 50 รายการ
3. กรองฝั่งซ้าย/ขวา ผลการลงจอด หรือค้นหาเลข episode แล้วกดรายการเพื่อเล่นย้อนหลัง กดรายการเดิมเพื่อเล่นซ้ำ หรือกด Return to live เพื่อกลับไปดูสด
4. ดู ACTION บนภาพ 0 คือไม่จุดเครื่องยนต์, 1 เครื่องยนต์ซ้าย, 2 เครื่องยนต์หลัก, 3 เครื่องยนต์ขวา ใช้ 1x เพื่อดูทีละ step ตามความเร็วปกติ

ประวัติอยู่ใน `logs/flights.sqlite3` ภายในแต่ละ run เก็บ seed และ action ทุก step รวมการสุ่มระหว่างเทรน ย้อนดูได้โดยไม่ต้องเปิด Viewer ขณะเทรน การกดข้ามก่อนจบหรือเล่นย้อนหลังจะไม่เพิ่มรายการใหม่ เก็บฐานข้อมูลนี้พร้อมโฟลเดอร์ run เมื่อย้ายเครื่อง

## ทำงานกับ run ที่เลือก

ตั้งตัวแปรนี้ใน Terminal ที่จะรันคำสั่งด้านล่าง เปลี่ยน path ให้ตรงกับงานที่ต้องการ โดยเฉพาะก่อนประเมินจริง

```sh
RUN=experiments/your-run-id
uv run poe config --config-dir "$RUN/configs" --snapshot "$RUN"
```

### เทรนต่อเฉพาะ run ที่หยุดก่อนครบงบ

```sh
uv run poe train --resume "$RUN" --config-dir "$RUN/configs"
```

ใช้ latest.pt และ config ที่บันทึกไว้ ห้ามใส่ --run-id พร้อม --resume ถ้าครบงบแล้วให้เริ่ม run ใหม่

### วิเคราะห์พฤติกรรมโดยไม่ใช้ชุดประเมินทางการ

```sh
uv run poe analyze --run-dir "$RUN" --pairs 20
```

ใช้ 20 คู่ซ้ายขวา รวม 40 เที่ยวจาก best.pt ใช้ `--pairs 0` เพื่ออ่านเฉพาะ CSV การรันซ้ำจะแทนที่ `diagnostics/behavior.json`

### ประเมินทางการและเก็บหลักฐาน

**เลือกโมเดลให้เรียบร้อยก่อนรัน** คำสั่ง evaluate ใช้ 20 เคสจริง ซ้าย 10 ขวา 10 และปฏิเสธการเขียนทับ `evaluation/results.csv` แนะนำให้ใส่ `--record-videos` ตั้งแต่ครั้งแรกเพื่อเก็บวิดีโอด้วย

```sh
uv run poe evaluate --run-dir "$RUN" --config-dir "$RUN/configs" --record-videos
uv run poe report --run-dir "$RUN"
uv run poe record --run-dir "$RUN" --config-dir "$RUN/configs"
```

evaluate ใช้ best.pt เป็นค่าเริ่มต้น ถ้าจำเป็นต้องเลือกไฟล์เองให้ใช้ `--checkpoint "$RUN/checkpoints/best.pt"` ภายใน run เดียวกัน ทั้ง evaluate และ record รองรับ `--device cpu` หรือ `--device cuda` คำสั่ง record ใช้ checkpoint ตามผลทางการและเพิ่ม demo เพื่อให้ครบ 5 คลิป โดยซ้ายและขวาอย่างน้อยฝั่งละ 2 คลิป การทำ demo ไม่มีผลต่อคะแนน

## หาผลลัพธ์

| ตำแหน่ง | ข้อมูล |
|---|---|
| `logs/` ที่ root | Console log แยกตามคำสั่ง |
| `$RUN/configs/` และ `$RUN/manifest.json` | ค่าจริงและข้อมูล run |
| `$RUN/checkpoints/` | best.pt, latest.pt และ checkpoint ตาม episode |
| `$RUN/logs/` | episodes.csv, validation.csv, rolling_metrics.csv และ tensorboard/ |
| `$RUN/videos/progress/` | คลิปซ้ายและขวาทุกครั้งที่ได้ Best ใหม่ รวมเที่ยวที่พลาด |
| `$RUN/evaluation/results.csv` | ผลทางการ |
| `$RUN/videos/evaluation/` และ `$RUN/videos/extra/` | วิดีโอทางการและ demo |
| `$RUN/reports/` | metrics.json, consistency.json และ plots/ |

บน macOS ใช้ `open "$RUN/videos/progress"` หรือ `open "$RUN/reports"` เพื่อเปิดใน Finder หลังสร้างไฟล์แล้ว
