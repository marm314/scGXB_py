set term postscript color enhanced font "Arial,16"
set output "scGW_B_vs_U.eps"
set key spacing 1.5 
set key bottom 
set xlabel "U/t (a.u.)"
set ylabel "E (a.u.)"
set xr [-5:0]
p "/home/marm314/TITOU/HFB/quack/attractive_hubbard/16sites/10e/10e_scGW.txt" u (-$1):2 w l lw 2 lc rgb "blue" title "scGW (Python)",\
"/home/marm314/TITOU/HFB/quack/attractive_hubbard/16sites/10e/10e_scGWB.txt" u (-$1):2 w p lw 2 lc rgb "red" title "scGWB (Fortran)",\
"scGWB.txt" u 1:2 w l lw 3 lc rgb "purple" title "scGWB (Python)",\
"scGF2.txt" u 1:2 w l lw 3 lc rgb "orange" title "scGF2 (Python)"

