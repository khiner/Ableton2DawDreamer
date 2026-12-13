import("stdfaust.lib");
tube = library("dynamic_tube.lib");

poly = library("polyphase.lib");
section(phases,b1,a1,a2) = poly.filter(phases,2,step) with {
    step(s,t,x) = b1*x-a1*y+t,x-a2*y,y with { y = x+s; };
};

// Minimum-phase antialias stages at 2x and 4x, with shared state across phases.

first = par(i,2,*(0.03480358139)) : seq(i,5,section(2,b1(i),a1(i),a2(i))) with {
    b1(i) = ba.selectn(5,i,(1.902598768,1.342908621,0.7973938949,0.4709455952,0.3289990115));
    a1(i) = ba.selectn(5,i,(0.1051324532,0.08420569024,0.05573816494,0.032669572,0.02091443305));
    a2(i) = ba.selectn(5,i,(0.02817093392,0.204043613,0.4554700144,0.6932619762,0.8986139547));
};

second = par(i,4,*(0.03856280971)) : seq(i,4,section(4,b1(i),a1(i),a2(i))) with {
    b1(i) = ba.selectn(4,i,(1.956519371,1.685508544,1.389753752,1.22482838));
    a1(i) = ba.selectn(4,i,(0.0273580218,0.152881782,0.3200943347,0.4602450141));
    a2(i) = ba.selectn(4,i,(0.02897449606,0.2293177089,0.5194116481,0.8284395282));
};

oversample(fn,x) = (2*x,0) : first : *(2),0,*(2),0 : second : par(i,4,fn)
                 : second : _,!,_,! : first : _,!;
channel = tube.channel(oversample,4);
process = channel,channel;
