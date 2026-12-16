import("stdfaust.lib");
level = hslider("level", 1, 0, 64, 0.000001);
balance = hslider("balance", 0, -1, 1, 0.000001);
width = hslider("width", 1, 0, 4, 0.000001);
gain = level * (1-checkbox("mute")) * hslider("pan_gain",1,0,1,.000001);
inputMode = nentry("input_mode",1,0,3,1);
selectChannels(l,r) = ba.if(inputMode>=2,r,l),ba.if((inputMode==0)|(inputMode==3),l,r);
dc(x) = ba.if(checkbox("dc_filter"),x : fi.highpass(1,5) : fi.highpass(1,5),x);
ms = checkbox("ms_mode");
msBalance = hslider("ms_balance",1,0,2,.000001);
keepSide(x) = ba.if(checkbox("bass_mono"),fi.highpass(3,hslider("bass_hz",120,50,500,.001),x),x);
stereo(l,r) = gain*sqrt(2)*cos(pan)*(mid+side), gain*sqrt(2)*sin(pan)*(mid-side)
with {
    pan = (balance+1)*ma.PI/4;
    mid = (l+r)*0.5*ba.if(ms,min(1,2-msBalance),1);
    side = keepSide((l-r)*0.5)*ba.if(ms,min(1,msBalance),width)*(1-checkbox("mono"));
};
process = selectChannels : (dc,dc) : (*(1-2*checkbox("invert_l")), *(1-2*checkbox("invert_r"))) : stereo;
