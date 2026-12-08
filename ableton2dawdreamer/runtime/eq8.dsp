import("stdfaust.lib");
import("eq8_curves.lib");
section(mode,g,f,q,x) = ba.selectn(7,mode,(x,fi.svf.hp(f,q,x),fi.svf.ls(f,q,g,x),
    fi.svf.bell(f,q,g,x),fi.svf.hp(f,q,x)+fi.svf.lp(f,q,x),fi.svf.hs(f,q,g,x),fi.svf.lp(f,q,x)));
band = bankBand(section);
