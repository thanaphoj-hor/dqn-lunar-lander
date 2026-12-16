# Observation

## English

The agent receives a `float32` vector at every environment step. By default it has nine elements: the first eight are the standard `LunarLander-v3` observation, and index 8 identifies the assigned target center. If `environment.yaml` sets `relative_x: true`, a tenth element is appended at index 9.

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
| 8 | `target_x` | Horizontal center of the assigned target zone; baseline is `-0.30` (left) or `+0.30` (right) |
| 9 (optional) | `relative_x` | Signed displacement `target_x - x`; positive means the target is to the right |

The assigned target remains fixed for the episode. Including `target_x` lets the policy distinguish otherwise similar lander states that require landing at different locations. The optional relative feature is derived from the current `x` and target center on every observation; it is not an independent sensor value. With it enabled, keep the ordered feature list and DQN input dimension consistent: the config validator resolves them to 10 automatically.

## ภาษาไทย

ในแต่ละ step ของ environment เอเจนต์จะได้รับเวกเตอร์ `float32` โดยค่าเริ่มต้นมี 9 ค่า: 8 ค่าแรกเป็น observation มาตรฐานจาก `LunarLander-v3` และ index 8 ระบุตำแหน่งกึ่งกลางเป้าหมาย หากตั้ง `relative_x: true` ใน `environment.yaml` ระบบจะเพิ่มค่าที่ 10 ที่ index 9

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
| 8 | `target_x` | จุดกึ่งกลางแนวนอนของโซนเป้าหมาย; ค่าเริ่มต้นคือ `-0.30` (ซ้าย) หรือ `+0.30` (ขวา) |
| 9 (ไม่บังคับ) | `relative_x` | ระยะเยื้องแบบมีเครื่องหมาย `target_x - x`; ค่าเป็นบวกเมื่อเป้าหมายอยู่ทางขวา |

ตำแหน่งเป้าหมายจะคงที่ตลอดทั้ง episode การใส่ `target_x` ช่วยให้ policy แยกแยะสถานะของยานที่คล้ายกันแต่ต้องลงจอดคนละตำแหน่ง ส่วน feature แบบ relative คำนวณใหม่จาก `x` และจุดกึ่งกลางเป้าหมายในทุก observation ไม่ใช่ค่าจากเซนเซอร์แยกต่างหาก เมื่อเปิดใช้ feature นี้ validator จะจัดลำดับ feature และ DQN input dimension เป็น 10 ให้อัตโนมัติ
