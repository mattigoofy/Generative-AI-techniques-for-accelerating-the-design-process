# Assignment machine thingie

- Input motion type: R
  - motor is rotational
- Output motion type: R
  - chain driven by sprocket shaft
- output speed: 3/5 = 0.6
  - speed ratio: input is always 1
- output position: [2.5, 0.0, 1.0]
  - Gearbox placed ~2.5 m from motor (belt length clearance)
  - Same horizontal plane (y = 0)
  - Sprocket center located ~1 m above floor level
- output motion vector: [0, 1, 0]
  - zie figuur
- bb: [3.0, 1.2, 1.5]
  - logisch volgens copilot
- price: 12500.0
  - logisch volgens copilot
- optimize: ["speed"]
  - Speed must stay within ±5%

# machine design case 9A

- Input motion type: R
  - motor is rotational
- Output motion type: R
  - zie figuur
- output speed: 2.4 
  - in text
- output position: [0.5, 0.0, -0.6]
  - Positive x → shift right from the motor
  - Negative z → drum sits lower so the rope can hang vertically
  - zie figuur
- output motion vector: [0, 1, 0]
  - zie figuur
- bb: [1.4, 0.6, 0.7]
  - zie figuur 
  - long, low-profile assembly mounted under a base
- price: 1000.0
  - logisch volgens copilot
- optimize: ["speed"]
  - 'unloading 100 bales in 30 minutes.'

