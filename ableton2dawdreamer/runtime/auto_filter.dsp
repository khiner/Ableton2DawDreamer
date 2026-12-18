import("auto_filter.lib");
process(l,r) = filter(fixedClock,l,r,l,r);
moving(l,r) = filter(movingClock,l,r,l,r);
