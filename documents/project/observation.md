# Observation

## English

The agent receives a nine-element `float32` vector at every environment step. The first eight values are the standard `LunarLander-v3` observation; the final value identifies the assigned target for the current episode.

| Index | Feature | Description |
|---:|---|---|
| 0 | `x` | Lander horizontal position |
| 1 | `y` | Lander vertical position |
| 2 | `vx` | Horizontal velocity |
| 3 | `vy` | Vertical velocity |
| 4 | `angle` | Lander angle |
| 5 | `angular_velocity` | Angular velocity |
| 6 | `left_contact` | Whether the left landing leg touches the ground (0 or 1) |
| 7 | `right_contact` | Whether the right landing leg touches the ground (0 or 1) |
| 8 | `target_x` | Horizontal center of the assigned target zone: `-0.30` (left) or `+0.30` (right) |

The assigned target remains fixed for the episode. Including `target_x` lets the policy distinguish otherwise similar lander states that require landing at different locations.

## ภาษาไทย

ในแต่ละ step ของ environment เอเจนต์จะได้รับเวกเตอร์ `float32` จำนวน 9 ค่า โดย 8 ค่าแรกเป็น observation มาตรฐานจาก `LunarLander-v3` และค่าตัวสุดท้ายระบุตำแหน่งเป้าหมายที่กำหนดให้กับ episode ปัจจุบัน

| Index | คุณลักษณะ | คำอธิบาย |
|---:|---|---|
| 0 | `x` | ตำแหน่งแนวนอนของยาน |
| 1 | `y` | ตำแหน่งแนวตั้งของยาน |
| 2 | `vx` | ความเร็วแนวนอน |
| 3 | `vy` | ความเร็วแนวตั้ง |
| 4 | `angle` | มุมเอียงของยาน |
| 5 | `angular_velocity` | ความเร็วเชิงมุม |
| 6 | `left_contact` | ขาซ้ายสัมผัสพื้นหรือไม่ (0 หรือ 1) |
| 7 | `right_contact` | ขาขวาสัมผัสพื้นหรือไม่ (0 หรือ 1) |
| 8 | `target_x` | จุดกึ่งกลางแนวนอนของโซนเป้าหมาย: `-0.30` (ซ้าย) หรือ `+0.30` (ขวา) |

ตำแหน่งเป้าหมายจะคงที่ตลอดทั้ง episode การใส่ `target_x` ช่วยให้ policy แยกแยะสถานะของยานที่คล้ายกัน แต่ต้องลงจอดคนละตำแหน่งได้
