shifter = library("shifter.dsp");
process(left,right,pitch,hz) = shifter.stereo(1,left,right,pitch,hz);
