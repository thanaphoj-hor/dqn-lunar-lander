# Reward

## English

The reward on each step includes the original `LunarLander-v3` shaping reward. The project adds one landing adjustment when the landing decision is made:

| Landing result | Additional adjustment |
|---|---:|
| Safe landing inside the assigned target zone | `+200` |
| Non-crash landing outside the assigned target zone, whether safe or unsafe | `-100` |
| Any other result | `0` |

The adjustment is applied once, not once per step. A safe landing requires both legs to contact the ground, the lander to settle, an absolute tilt of at most `10°`, and absolute horizontal, vertical, and angular velocities of at most `0.10`. The lander's horizontal position must also be inside the assigned zone. The left zone spans `[-0.45, -0.15]`; the right zone spans `[0.15, 0.45]`. Endpoints are included.

An adjustment of `0` means no project-specific bonus or penalty; the original environment reward still applies. In particular, a crash or other failure does not receive this landing adjustment.

## ภาษาไทย

Reward ในแต่ละ step ประกอบด้วย shaping reward เดิมของ `LunarLander-v3` และโปรเจกต์จะเพิ่ม adjustment หนึ่งครั้งเมื่อตัดสินผลการลงจอด:

| ผลการลงจอด | Adjustment เพิ่มเติม |
|---|---:|
| ลงจอดอย่างปลอดภัยภายในโซนเป้าหมายที่กำหนด | `+200` |
| ลงจอดนอกโซนเป้าหมายโดยไม่ crash ไม่ว่าจะปลอดภัยหรือไม่ | `-100` |
| ผลลัพธ์อื่น | `0` |

Adjustment นี้ให้เพียงครั้งเดียว ไม่ได้ให้ซ้ำทุก step การลงจอดอย่างปลอดภัยต้องให้ขาทั้งสองข้างสัมผัสพื้น ยานหยุดนิ่ง มีมุมเอียงสัมบูรณ์ไม่เกิน `10°` และความเร็วสัมบูรณ์ทั้งแนวนอน แนวตั้ง และเชิงมุมไม่เกิน `0.10` นอกจากนี้ตำแหน่งแนวนอนของยานต้องอยู่ภายในโซนเป้าหมายที่กำหนด โซนซ้ายคือ `[-0.45, -0.15]` และโซนขวาคือ `[0.15, 0.45]` โดยนับรวมจุดปลายช่วง

Adjustment `0` หมายถึงไม่มีโบนัสหรือบทลงโทษเพิ่มเติมจากโปรเจกต์ แต่ reward เดิมของ environment ยังคงมีผล กรณี crash หรือความล้มเหลวอื่นจะไม่ได้รับ landing adjustment นี้
