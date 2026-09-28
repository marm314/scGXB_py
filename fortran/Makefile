QROOT   = /home/marm314/Installers/Quack/QuAcK
IDIR    = $(QROOT)/include
LDIR    = $(QROOT)/lib

FC      = gfortran
FFLAGS  = -I$(IDIR) -J. -cpp -fbacktrace -g -O2 -ffree-line-length-none -fallow-argument-mismatch -fopenmp
LIBS    = $(LDIR)/HF.a $(LDIR)/AOtoMO.a $(LDIR)/utils.a $(LDIR)/Quadrature.a -lblas -llapack

SRCS    = $(wildcard src/*.f90)
OBJS    = $(SRCS:src/%.f90=%.o) main.o

all: scgwb_dimer.x

%.o: src/%.f90
	$(FC) $(FFLAGS) -c $< -o $@

main.o: main.f90
	$(FC) $(FFLAGS) -c $< -o $@

scgwb_dimer.x: $(OBJS)
	$(FC) $(FFLAGS) $(OBJS) $(LIBS) -o $@

clean:
	rm -f *.o *.mod scgwb_dimer.x
