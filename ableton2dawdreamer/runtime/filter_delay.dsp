import("stdfaust.lib");
filterDelay = library("filter_delay.lib");

tap = nentry("tap",2,1,3,1);
dry = hslider("dry",0,0,1,.00001);
process(l,r) = (dry*l,dry*r,filterDelay.tap(
    filterDelay.sources(l,r) : select3(int(tap-1)),
    checkbox("filter_on"), filterDelay.delayTime(hslider("milliseconds",125,1,5000,.0001),
        hslider("sync_division",0,0,10000,.0001), hslider("sync_offset",0,-.5,.5,.00001)),
    hslider("feedback",.5,0,.95,.000001), filterDelay.stepCutoff(hslider("hz",1000,50,18000,.001), nentry("hz_step_frame",0,0,15,1)),
    hslider("octaves",2,.5,9,.00001), hslider("pan",0,-1,1,.00001),
    hslider("level",1,0,2,.00001))) :> si.bus(2);
