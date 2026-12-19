"""Four fills and two settlements on fictional ferry routes. Standard JSON Lines."""
DEMO = """\
{"type":"checkpoint","at":"2026-01-01T00:00:00Z","scope":"fiction","cash":"20.00","positions":{},"events":0,"verified":true,"flow_after":null,"mark_policy":"provided"}
{"type":"fill","at":"2026-01-01T01:00:00Z","scope":"fiction","id":"f1","order_id":"o1","ticker":"RED","book_side":"bid","count_fp":"1.50","yes_price_dollars":"0.4000","fee_cost":"0.01"}
{"type":"fill","at":"2026-01-01T01:00:00Z","scope":"fiction","id":"f2","order_id":"o1","ticker":"RED","book_side":"bid","count_fp":"0.50","yes_price_dollars":"0.4100","fee_cost":"0.005"}
{"type":"fill","at":"2026-01-01T02:00:00Z","scope":"fiction","id":"f3","order_id":"o2","ticker":"BLUE","book_side":"ask","count_fp":"1.00","yes_price_dollars":"0.5000","fee_cost":"0.01"}
{"type":"checkpoint","at":"2026-01-01T12:00:00Z","scope":"fiction","cash":"18.67","positions":{"RED":{"position_fp":"2","mark_dollars":"0.45"},"BLUE":{"position_fp":"-1","mark_dollars":"0.50"}},"events":3,"verified":true,"flow_after":{"id":"funds","amount":"10"},"mark_policy":"provided"}
{"type":"fill","at":"2026-01-01T16:00:00Z","scope":"fiction","id":"f4","order_id":"o3","ticker":"RED","book_side":"ask","count_fp":"0.50","yes_price_dollars":"0.5600","fee_cost":"0.01"}
{"type":"settlement","at":"2026-01-01T18:00:00Z","scope":"fiction","id":"s1","ticker":"RED","result":"no","position_fp":"1.50","revenue":"0","fee_cost":"0"}
{"type":"settlement","at":"2026-01-01T19:00:00Z","scope":"fiction","id":"s2","ticker":"BLUE","result":"no","position_fp":"-1","revenue":"1","fee_cost":"0"}
{"type":"rebate","at":"2026-01-01T20:00:00Z","scope":"fiction","id":"r","amount":"0.005"}
{"type":"fee","at":"2026-01-01T21:00:00Z","scope":"fiction","id":"c","amount":"0.01"}
{"type":"adjustment","at":"2026-01-01T22:00:00Z","scope":"fiction","id":"a","amount":"-0.02"}
{"type":"checkpoint","at":"2026-01-02T00:00:00Z","scope":"fiction","cash":"29.915","positions":{},"events":6,"verified":true,"flow_after":{"id":"refund","amount":"-5"},"mark_policy":"provided"}
{"type":"checkpoint","at":"2026-01-02T12:00:00Z","scope":"fiction","cash":"24.915","positions":{},"events":0,"verified":true,"flow_after":null,"mark_policy":"provided"}
"""
