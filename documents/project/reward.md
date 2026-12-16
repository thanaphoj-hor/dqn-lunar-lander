# Reward

## English

The reward each step is the original `LunarLander-v3` reward, plus any configured shaping correction and (once, when the episode ends) the landing adjustment. The default shaping mode is `original`; `reward.yaml` can instead set `shaping: target_relative`:

| Shaping mode | Effect |
|---|---|
| `original` | Keep the environment's original position shaping reward. |
| `target_relative` | Add the change in `100 × (hypot(x, y) − hypot(x − target_x, y))` on each nonterminal step. The offset is initialized on reset; no correction is added on termination or truncation. |

The landing adjustment uses these default amounts:

| Landing result | Additional adjustment |
|---|---:|
| Safe landing inside the assigned target zone | `+200` |
| Non-crash landing outside the assigned target zone, whether safe or unsafe | `-100` |
| Unsafe landing inside the assigned target zone | `0` |
| Crash or other failure before landing | `0` |

These amounts are configurable as `success_bonus` and `wrong_zone_adjustment`. A safe landing requires both legs to contact the ground, the lander body to settle, an absolute tilt no greater than `max_tilt_degrees` (default `10°`), and absolute horizontal, vertical, and angular velocities no greater than `max_abs_velocity` (default `0.10`). Target success additionally requires the lander's horizontal position to be inside its assigned zone. With the default centers and width, the left zone is `[-0.45, -0.15]` and the right zone is `[0.15, 0.45]`; endpoints count as inside. The centers, width, and safe-landing thresholds are configurable in `environment.yaml`.

Precision adjustment is off by default. When `precision_enabled` is true, an in-zone landing gets `precision_bonus` (default `+50`) only if both legs first touch on the same step and the horizontal position is within `center_tolerance` of the assigned center both at first contact and at rest. Otherwise it gets `precision_penalty` (default `-50`). Precision does not apply outside the assigned zone, where the wrong-zone adjustment remains in effect. The tolerance must fit within half the target-zone width.

An adjustment of `0` means no project-specific landing bonus or penalty; the environment reward (and any selected shaping correction) still applies. Episode returns reconcile as `base_return + shaping_return + reward_adjustment`.

Implementation: `env/reward/reward.py` classifies landings and selects configured adjustments; `env/reward/precision.py` calculates optional precision adjustments; `env/reward/wrapper.py` adds shaping and landing adjustments to the Gymnasium reward. `env/landing.py` holds landing facts and physical outcome classification.

## ภาษาไทย

Reward ในแต่ละ step ประกอบด้วย reward เดิมของ `LunarLander-v3` บวก shaping correction ที่ตั้งค่าไว้ และ landing adjustment ซึ่งเพิ่มเพียงครั้งเดียวเมื่อจบ episode ค่า shaping เริ่มต้นคือ `original`; ใน `reward.yaml` สามารถตั้ง `shaping: target_relative` ได้:

| Shaping mode | ผลที่ได้ |
|---|---|
| `original` | ใช้ position shaping reward เดิมของ environment |
| `target_relative` | เพิ่มผลต่างของ `100 × (hypot(x, y) − hypot(x − target_x, y))` ในแต่ละ step ที่ยังไม่จบ โดยตั้งค่า offset ตอน reset และไม่เพิ่ม correction เมื่อ terminated หรือ truncated |

Landing adjustment ใช้ค่าตั้งต้นดังนี้:

| ผลการลงจอด | Adjustment เพิ่มเติม |
|---|---:|
| ลงจอดอย่างปลอดภัยภายในโซนเป้าหมายที่กำหนด | `+200` |
| ลงจอดนอกโซนเป้าหมายโดยไม่ crash ไม่ว่าจะปลอดภัยหรือไม่ | `-100` |
| ลงจอดไม่ปลอดภัยภายในโซนเป้าหมาย | `0` |
| Crash หรือความล้มเหลวอื่นก่อนลงจอด | `0` |

จำนวนเหล่านี้ตั้งค่าได้ผ่าน `success_bonus` และ `wrong_zone_adjustment` การลงจอดอย่างปลอดภัยต้องให้ขาทั้งสองข้างสัมผัสพื้น ลำตัวยานหยุดนิ่ง มุมเอียงสัมบูรณ์ไม่เกิน `max_tilt_degrees` (ค่าเริ่มต้น `10°`) และความเร็วสัมบูรณ์ทั้งแนวนอน แนวตั้ง และเชิงมุมไม่เกิน `max_abs_velocity` (ค่าเริ่มต้น `0.10`) การสำเร็จตามเป้าหมายยังต้องให้ตำแหน่งแนวนอนอยู่ในโซนที่กำหนดด้วย เมื่อใช้ศูนย์กลางและความกว้างเริ่มต้น โซนซ้ายคือ `[-0.45, -0.15]` และโซนขวาคือ `[0.15, 0.45]` โดยนับรวมจุดปลายช่วง สามารถปรับศูนย์กลาง ความกว้าง และเกณฑ์การลงจอดปลอดภัยได้ใน `environment.yaml`

Precision adjustment ปิดไว้เป็นค่าเริ่มต้น เมื่อเปิด `precision_enabled` การลงจอดในโซนจะได้ `precision_bonus` (ค่าเริ่มต้น `+50`) เฉพาะเมื่อขาทั้งสองข้างสัมผัสพื้นพร้อมกันใน step แรก และตำแหน่งแนวนอนอยู่ในระยะ `center_tolerance` จากจุดกึ่งกลางทั้งตอนสัมผัสครั้งแรกและตอนหยุดนิ่ง หากไม่ครบเงื่อนไขจะได้ `precision_penalty` (ค่าเริ่มต้น `-50`) Precision ไม่มีผลเมื่อลงจอดนอกโซน ซึ่งใช้ wrong-zone adjustment ตามเดิม โดย tolerance ต้องไม่เกินครึ่งหนึ่งของความกว้างโซน

Adjustment `0` หมายถึงไม่มีโบนัสหรือบทลงโทษจากโปรเจกต์สำหรับการลงจอด แต่ reward ของ environment (และ shaping correction ที่เลือกไว้) ยังคงมีผล ผลรวม reward ของ episode คำนวณได้จาก `base_return + shaping_return + reward_adjustment`

ตำแหน่งโค้ด: `env/reward/reward.py` จำแนกผลการลงจอดและเลือก adjustment, `env/reward/precision.py` คำนวณ precision adjustment ที่เลือกเปิดได้, `env/reward/wrapper.py` รวม shaping และ landing adjustment เข้ากับ Gymnasium reward ส่วน `env/landing.py` เก็บข้อมูลและการจำแนกผลทางกายภาพของการลงจอด
