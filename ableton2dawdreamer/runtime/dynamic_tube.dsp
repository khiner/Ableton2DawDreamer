tube = library("dynamic_tube.lib");
direct(fn,x) = fn(x);
channel = tube.channel(direct,0);
process = channel,channel;
