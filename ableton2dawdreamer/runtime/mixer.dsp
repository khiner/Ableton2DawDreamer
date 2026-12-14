level = hslider("level", 1, 0, 64, 0.000001);
// Each input contributes to two outputs. Balance uses just the diagonal.
ll = hslider("ll", 1, 0, 1.5, 0.000001);
lr = hslider("lr", 0, 0, 1, 0.000001);
rl = hslider("rl", 0, 0, 1, 0.000001);
rr = hslider("rr", 1, 0, 1.5, 0.000001);
process(l,r) = level*(l*ll + r*rl), level*(l*lr + r*rr);
