import("stdfaust.lib");
low = hslider("low",1,0.17,5.7,0.00001);
mid = ba.linear2db(hslider("mid",1,0.24,4.01,0.00001));
high = hslider("high",1,0.17,5.7,0.00001);
hz = hslider("hz",1500,119.99,7500.01,0.001);
level = hslider("level",1,0.24,4.01,0.00001);
hp(x) = select2(checkbox("highpass"),x,fi.highpass(1,80,x));
lp = fi.svf.lp(min(0.499*ma.SR,22000-16183*max(0,1-high)),0.67);
channel = hp : fi.svf.ls(201-(low-0.18)*100/5.42,0.606319,ba.linear2db(low)) : fi.svf.bell(hz,0.5,mid)
             : fi.svf.hs(2900,0.606319,ba.linear2db(high)) : lp : *(level);
process = channel,channel;
