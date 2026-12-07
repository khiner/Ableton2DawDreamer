import("stdfaust.lib");
level = hslider("level", 1, 0, 64, 0.000001);
pan = hslider("pan", 0, -1, 1, 0.000001);
process = *(level * sqrt(2) * cos((pan+1)*ma.PI/4)), *(level * sqrt(2) * sin((pan+1)*ma.PI/4));
