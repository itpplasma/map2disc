import numpy as np
def real_dft_mat(x_in,x_out,nfp=1,modes=None,deriv=0):
    '''
    Flexible Direct Fourier Transform for real data
    takes an input array of equidistant points in [0,2pi/nfp[ (exclude endpoint!), 
    evaluate the discrete fourier transform with the given 1d mode vector (all >=0) using the input points x_in, then evaluate the inverse transform (or its derivative deriv>0) on the output points x_out anywhere...
    len(x_in) must be > 2*max(modes)
    output is the matrix that transforms real function to real function [derivative]:
     f^deriv(x_out) = Mat f(x_in) (can then be used to do 2d transforms with matmul!)

    nfp is the number of field periods, default 1 (int), all modes are multiples of nfp

    '''
    if(modes is None):
        modes=np.arange((len(x_in)-1)//2+1) # all modes up to Nyquist
    assert(np.abs(x_in[-1]+(x_in[1]-x_in[0])-x_in[0] -2*np.pi/nfp) < 1.0e-8),"x_in must be equidistant in [0,2pi/nfp["
    assert(np.all(modes>=0)) ,"modes must be positive" 
    zeromode=np.where(modes==0)
    assert( len(zeromode)<=1 ),"only one zero mode allowed"
    maxmode=np.amax(modes)
    assert(len(x_in)> 2*maxmode),f"number of sampling points ({len(x_in)}) > 2*maxmodenumber/nfp ({maxmode})"
    # matrix for forward transform
    modes_forward= np.exp(1j*nfp*(modes[:,None]*x_in[None,:]))
    mass_re=modes_forward.real @ modes_forward.real.T
    mass_im=modes_forward.imag @ modes_forward.imag.T
    diag_re=np.copy(np.diag(mass_re))
    diag_im=np.copy(np.diag(mass_im))

    assert(np.all(np.abs(mass_re-np.diag(diag_re)) < 1.0e-8)),"massre must be diagonal"
    assert(np.all(np.abs(mass_im-np.diag(diag_im)) < 1.0e-8)),"massim must be diagonal"
    diag_im[zeromode]=1 # imag (=sin) is zero at zero mode
    assert(np.all(diag_re > 0.))
    assert(np.all(diag_im > 0.))

    # inverse mass matrix applied (for real and imag)
    modes_forward_mod= np.diag(1/diag_re) @ modes_forward.real + np.diag(1j/diag_im) @ modes_forward.imag
    if(deriv==0):
        modes_back= np.exp(-1j*nfp*(modes[None,:]*x_out[:,None]))
    else:
        modes_back= (-1j*nfp*modes[None,:])**deriv * np.exp(-1j*nfp*(modes[None,:]*x_out[:,None]))
    Mat = (modes_back @ modes_forward_mod).real
    return Mat



#test functions
def exfunc(x):
    return x*0 + 3 + 1.4*np.sin(2*x+0.4) + 0.3*np.cos(4*x-0.3)
def exfuncd(x):
    return x*0 + 2*1.4*np.cos(2*x+0.4) - 4*0.3*np.sin(4*x-0.3)
def exfuncdd(x):
    return x*0 - 4*1.4*np.sin(2*x+0.4) - 16*0.3*np.cos(4*x-0.3)

#test
def test_real_dft_mat(nzeta_test,nzeta_up):

    zeta_test=np.linspace(0,np.pi,nzeta_test,endpoint=False)  # data on one field period nfp=2 -> modes must be multiples of 2...
    zeta_up=np.linspace(0,2*np.pi,nzeta_up,endpoint=False)

    f1 = exfunc(zeta_test)

    #modes=np.asarray([4,2,0])

    evalmat = real_dft_mat(zeta_test,zeta_up,nfp=2)
    f3 = evalmat @ f1

    dmat = real_dft_mat(zeta_test,zeta_up,deriv=1,nfp=2)

    df3= dmat @ f1

    ddmat = real_dft_mat(zeta_test,zeta_up,deriv=2,nfp=2)

    ddf3= ddmat @ f1

    assert(np.allclose(f3,exfunc(zeta_up)))
    assert(np.allclose(df3,exfuncd(zeta_up)))
    assert(np.allclose(ddf3,exfuncdd(zeta_up)))

######################################
#execute tests:
for nz,nz_up in [(10,14),(11,14),(12,17),(13,17)]:
    print(f"test real_dft_mat with nz={nz} and nz_up={nz_up}")
    test_real_dft_mat(nz,nz_up)
print("real_dft_mat tests passed")

######################################

def mn_to_tz(theta1d,zeta1d,m1d,n1d,xc2d=None,xs2d=None):
    '''
    evaluate a 2d fourier series x(theta,zeta) = sum_mn (xc_mn cos(m*theta-n*zeta)+ xs_mn sin(m*theta-n*zeta) ) on a meshgrid of theta1d X zeta1d
    making use of the tensor product to speed up the evaluation
    Input:
    theta1d : 1d array of angle in 2pi in poloidal direction
    zeta1d  : 1d array of angle in 2pi in toroidal direction
    m1d     : 1d array of integer poloidal mode numbers, size must be equal to first dimension of xc2d, xs2d
    n1d     : 1d array of integer toroidal mode numbers, size must be equal to second dimension of xc2d, xs2d
    xc2d    : 2d array of coefficients m,n for cos(m*theta-n*zeta),  dimension is of len(m1d) X  len(n1d)
    xs2d    : 2d array of coefficients m,n for sin(m*theta-n*zeta),  dimension is of len(m1d) X  len(n1d)
    Output:
    x2d     : 2d array of values of the 2d fourier series, dimension is of len(theta1d) X len(zeta1d)
    '''
    assert((xc2d is not None) or (xs2d is not None))
    if(xc2d is not None):    
        assert(xc2d.shape == (len(m1d),len(n1d)))
    if(xs2d is not None):
        assert(xs2d.shape == (len(m1d),len(n1d)))
    
    sin_mt=np.sin(np.outer(theta1d,m1d))
    cos_mt=np.cos(np.outer(theta1d,m1d))
    sin_nz=np.sin(np.outer(n1d,zeta1d))
    cos_nz=np.cos(np.outer(n1d,zeta1d))
    
    Lt=len(theta1d); Lz=len(zeta1d); Lm = len(m1d); Ln = len(n1d)
    #  xout= (  cos_mt @ xc2d @ cos_nz + sin_mt @ xc2d @ sin_nz
    #         + sin_mt @ xs2d @ cos_nz - cos_mt @ xs2d @ sin_nz )
    # performance, number of multiplications: 
    # - first bracket m*theta then apply n*zeta: [1,2]*Lt*Lm*Ln + Lt*Ln*Lz = Lt*Ln*([1,2]*Lm+Lz)
    # - first bracket n*zeta then apply m*theta: [1,2]*Lm*Ln*Lz + Lt*Lm*Lz = Lz*Lm*([1,2]*Ln+Lt)
    onetwo=(xc2d is not None)*1+(xs2d is not None)*1
    mfirst = Lt*Ln*(onetwo*Lm+Lz) < Lz*Lm*(onetwo*Ln+Lt)    
    if(xc2d is not None):
        if(xs2d is None): # only xc2d
            if(mfirst):
                xout=( cos_mt @   xc2d ) @ cos_nz   + ( sin_mt @   xc2d ) @ sin_nz
            else:
                xout=  cos_mt @ ( xc2d   @ cos_nz ) +   sin_mt @ ( xc2d   @ sin_nz )
        else: # xc2d and xs2d
            if(mfirst):
                xout= ( cos_mt @ xc2d + sin_mt @ xs2d ) @ cos_nz + ( sin_mt @ xc2d - cos_mt @ xs2d ) @ sin_nz 
            else:
                xout=   cos_mt @ ( xc2d @ cos_nz - xs2d @ sin_nz ) + sin_mt @ ( xc2d @ sin_nz + xs2d @ cos_nz )  
    else: # only xs2d
        if(mfirst):
            xout=( sin_mt @   xs2d ) @ cos_nz   - ( cos_mt @   xs2d ) @ sin_nz
        else:
            xout=  sin_mt @ ( xs2d   @ cos_nz ) -   cos_mt @ ( xs2d   @ sin_nz )

    return xout  


def tz_to_mn(theta1d,zeta1d,m1d,n1d,x2d=None,sincos=None,testmass=True):
    '''
    project a 2d data given on a meshgrid of theta1d X zeta1d to a 2d real fourier series:
        xc_mn = 1/norm_mn * sum_tz (x(theta,zeta)* cos(m*theta-n*zeta) 
    or 
        xs_mn = 1/norm_mn *sum_tz (x(theta,zeta) sin(m*theta-n*zeta) 
    making use of the tensor product to speed up the evaluation
    Input:
    theta1d : 1d array of angle in 2pi in poloidal direction: careful, this is now an integration, so it has to be equidistant without the periodic endpoint, [0,2pi[ 
    zeta1d  : 1d array of angle in 2pi in toroidal direction  careful, this is now an integration, so it has to be equidistant [0,2pi[
    m1d     : 1d array of integer poloidal mode numbers, size equals first dimension of xc2d, xs2d
    n1d     : 1d array of integer toroidal mode numbers, size equals second dimension of xc2d, xs2d
    x2d    : 2d array of values on the meshgrid (theta1d) X (zeta1d)
    sincos : either sine,cosine or both to be projected!
    testmass : check if mass matrix (int(cos_m1,cos_m2)  , int(cos_n1,cos_n2)) is diagonal with the chosen poloidal / toroidal points
    Output:
    xc2d    : 2d array of coefficients m,n for cos(m*theta-n*zeta),  dimension is of len(m1d) X  len(n1d) (single output if sincos="cos" or first output when sincos="sincos")
    xs2d    : 2d array of coefficients m,n for sin(m*theta-n*zeta),  dimension is of len(m1d) X  len(n1d) (single output if sincos="sin" or second output if sincos="sincos")
    '''
    assert(sincos=="sin" or sincos=="cos" or sincos=="sincos")
    assert(x2d is not None)
    sin_mt=np.sin(np.outer(m1d,theta1d))
    cos_mt=np.cos(np.outer(m1d,theta1d))
    sin_nz=np.sin(np.outer(zeta1d,n1d))
    cos_nz=np.cos(np.outer(zeta1d,n1d))
    
    Lt=len(theta1d); Lz=len(zeta1d); Lm = len(m1d); Ln = len(n1d)
    
    bases={}
    bases["sin_mt"] = {"mat":sin_mt,"mode1d":m1d}
    bases["cos_mt"] = {"mat":cos_mt,"mode1d":m1d}
    bases["sin_nz"] = {"mat":sin_nz.T,"mode1d":n1d}
    bases["cos_nz"] = {"mat":cos_nz.T,"mode1d":n1d}

    #check mass matrix to be diagonal, extract the diagonal   
    for key,base in bases.items():
        mass=base["mat"] @ base["mat"].T
        #check mass matrix,  equal absolute mode numbers => non-zero entry in mass matrix (includes diagonal)
        filter=(np.abs(base["mode1d"][:,None])-np.abs(base["mode1d"][None,:])==0)*1
        maxerr = np.amax(np.abs(mass-mass*filter))
        assert maxerr < 1e-10 , f" {key} mass matrix not diagonal, maxerr = {maxerr} > 1e-10"
                  
    # divide by norm of cosine / sine of each mode m,n (use cosine since)     
    # 1/norm, from sum_Lt sum_lz 
    sdiag=np.ones((Lm,Ln))/(0.5*Lt*Lz)
    # set m=0,n=0 mode to half
    sdiag[np.where(m1d==0),np.where(n1d==0)]*=0.5
    #set zero m=0,n<0 modes!
    filter_m0_nneg =((m1d[:,None]==0)*(n1d[None,:]<0))*(-1)+1
    sdiag*=filter_m0_nneg

    #  xc2d=   cos_mt @ x2D @ cos_nz + sin_mt @ x2d @ sin_nz
    #  xs2d=   sin_mt @ x2d @ cos_nz - cos_mt @ x2d @ sin_nz )
   
    xtz_cos_nz = x2d @ cos_nz 
    xtz_sin_nz = x2d @ sin_nz
    if(sincos=="cos"):
        xc2d = (cos_mt @ xtz_cos_nz + sin_mt @ xtz_sin_nz)*sdiag 
        return xc2d
    if(sincos=="sin"):
        xs2d = (sin_mt @ xtz_cos_nz - cos_mt @ xtz_sin_nz)*sdiag
        return xs2d
    if(sincos=="sincos"):
        xc2d= (cos_mt @ xtz_cos_nz + sin_mt @ xtz_sin_nz)*sdiag 
        xs2d= (sin_mt @ xtz_cos_nz - cos_mt @ xtz_sin_nz)*sdiag
        return xc2d,xs2d
    

# tests
def test_mn_tz(M,N):
    m1d=np.arange(0,M+1)
    n1d=np.arange(-N,N+1)
    rbc=np.random.rand(M+1,2*N+1)
    zbs=np.random.rand(M+1,2*N+1)
    rbc[0,0:N]=0.    # set m=0 n=-N...-1 to zero
    zbs[0,0:N+1]=0.  # set m=0 n=-N...0 to zero
    
    theta1d=np.linspace(0,2*np.pi,2*M+1,endpoint=False)
    theta1d+=0.5*(theta1d[1]-theta1d[0])
    zeta1d=np.linspace(0,2*np.pi,2*N+1,endpoint=False)
    zeta1d+=0.5*(zeta1d[1]-zeta1d[0])
    #to real
    Rout = mn_to_tz(theta1d,zeta1d,m1d,n1d,xc2d=rbc)
    Zout = mn_to_tz(theta1d,zeta1d,m1d,n1d,xs2d=zbs)

    #to fourier
    rbc_out=tz_to_mn(theta1d,zeta1d,m1d,n1d,x2d=Rout,sincos="cos")
    zbs_out=tz_to_mn(theta1d,zeta1d,m1d,n1d,x2d=Zout,sincos="sin")

    assert np.allclose(rbc,rbc_out)
    assert np.allclose(zbs,zbs_out)

print("test mn_to_tz and back")
test_mn_tz(6,7)
print("test passed")
