# Action

## English

The agent selects one discrete action per environment step. The four actions control the engines as follows:

| Action | Command |
|---:|---|
| 0 | Do nothing |
| 1 | Fire the left orientation engine |
| 2 | Fire the main engine |
| 3 | Fire the right orientation engine |

The action space is discrete; the agent does not directly choose a continuous thrust level or combine multiple actions in one step.

## ภาษาไทย

เอเจนต์เลือก action แบบไม่ต่อเนื่องหนึ่งค่าในแต่ละ environment step โดย action ทั้ง 4 ควบคุมเครื่องยนต์ดังนี้:

| Action | คำสั่ง |
|---:|---|
| 0 | ไม่จุดเครื่องยนต์ |
| 1 | จุดเครื่องยนต์ปรับทิศทางด้านซ้าย |
| 2 | จุดเครื่องยนต์หลัก |
| 3 | จุดเครื่องยนต์ปรับทิศทางด้านขวา |

Action space เป็นแบบไม่ต่อเนื่อง เอเจนต์ไม่ได้เลือกระดับแรงขับแบบต่อเนื่องหรือสั่งหลาย action พร้อมกันในหนึ่ง step
