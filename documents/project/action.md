# Action

## English

The agent selects exactly one discrete action per environment step. The environment and DQN output are fixed to four actions:

| Action | Command |
|---:|---|
| 0 | Do nothing |
| 1 | Fire the left orientation engine |
| 2 | Fire the main engine |
| 3 | Fire the right orientation engine |

The action space is `Discrete(4)`. The policy selects the action with the highest estimated Q-value (or a random action during training exploration). It cannot choose a continuous thrust level or combine engines in one step. `environment.yaml` has an `action_count` setting, but the supported value is fixed at `4`.

## ภาษาไทย

เอเจนต์เลือก action แบบไม่ต่อเนื่องเพียงหนึ่งค่าต่อ environment step โดย environment และ output ของ DQN กำหนดไว้ตายตัวที่ 4 action:

| Action | คำสั่ง |
|---:|---|
| 0 | ไม่จุดเครื่องยนต์ |
| 1 | จุดเครื่องยนต์ปรับทิศทางด้านซ้าย |
| 2 | จุดเครื่องยนต์หลัก |
| 3 | จุดเครื่องยนต์ปรับทิศทางด้านขวา |

Action space คือ `Discrete(4)` policy เลือก action ที่มีค่า Q สูงสุด (หรือสุ่ม action ระหว่าง exploration ในช่วง train) เอเจนต์ไม่สามารถเลือกระดับแรงขับแบบต่อเนื่องหรือสั่งหลายเครื่องยนต์พร้อมกันในหนึ่ง step ได้ ค่า `action_count` ใน `environment.yaml` เปลี่ยนไม่ได้ โดยรองรับเฉพาะ `4`
