import("stdfaust.lib");
filterDelay = library("filter_delay.lib");

dry = hslider("dry",0,0,1,.00001);
tap(i,x) = filterDelay.tap(x, checkbox("filter_on_%i"),
    filterDelay.delayTime(hslider("milliseconds_%i",125,1,5000,.0001),
        hslider("sync_division_%i",0,0,10000,.0001), hslider("sync_offset_%i",0,-.5,.5,.00001)), hslider("feedback_%i",0,0,.95,.000001),
    filterDelay.stepCutoff(hslider("hz_%i",1000,50,18000,.001), nentry("hz_step_frame_%i",0,0,15,1)), hslider("octaves_%i",2,.5,9,.00001),
    hslider("pan_%i",0,-1,1,.00001), hslider("level_%i",0,0,2,.00001));
process(l,r) = (dry*l,dry*r,(filterDelay.sources(l,r) : par(i,3,tap(i+1)))) :> si.bus(2);
