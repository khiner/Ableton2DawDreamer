bands = library("multiband.lib");
process(l,r,kl,kr) = bands.replay(l,r,l,r,kl,kr);
