#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Aug 25 14:33:57 2022

@author: kendra
"""

#GT
#GT = (delta^2) * (changIn[threePointFilter[theta]]/changeIn[xi])^2
#This program will read in raw (or slightly aultered) data from the thermister array.
#It will then, using filters, make GT. GT will then be saved.
#GT will be compared to tau in a later program to determine its usefullness as a modeling tool.


#Libraries
import numpy as np
import scipy as sp
import matplotlib.pyplot as plt
from matplotlib import rc
import matplotlib.gridspec as gridspec
from numpy.fft import fft, ifft
from scipy.stats import binned_statistic


#Read in data ----------
# ---------------------------------------------
# Path to data directory
dir = 'Thermistor Data/20220720_Array_Full_15K_35mmSpacing.txt'
# ---------------------------------------------

dat_t = np.genfromtxt(dir,dtype='float32',skip_header=51)

nt_r = dat_t.shape[0] #Number of datapoints
thermbiased = np.zeros((11,nt_r),dtype='float')
#q_r = np.zeros(ns_r,dtype='float')

# Pass data to array
for k in range(11):
    thermbiased[k,:] = dat_t[:,k];

delta_x=0.035


#Remove temperature bias ----------
def retempbias(therm,avgtemp):
    thermub = np.zeros(therm.shape)
    thermub[:] = therm[:] - np.mean(therm) + avgtemp
    return thermub


#Three point filter ----------
def filter3pnt(therm1, therm2, therm3):
    #print ('called')
    
    thermfilt = np.zeros(therm1.size)
    for i in range(therm1.size):
        thermfilt[i] = (therm1[i]+therm2[i]+therm3[i])/3.0
    
    return (thermfilt)


#Time filtering ----------
def create_transfer_function(freq,delta_t,f_type):
    '''Creates filter transfer function for filtering timeseries data.
    freq    -> array of frequencies for a signal
    delta_t -> filter width in time
    f_type -> Filter type (= 'box', 'gaussian', or 'cutoff')
    '''

    #Length of array of frequencies
    n = freq.shape[0]

    #Initialize transfer function
    G_hat = np.zeros(n//2,dtype='float64')

    #Assemble filter transfer function

    #Box (or tophat) filter -----------------------
    if f_type == 'box':

        #Assemble transfer function
        for i in range(n//2):
            G_hat[i] = (np.sin(freq[i]*delta_t/2.0) + 1.e-8)/(freq[i]*delta_t/2.0 + 1.e-8)

    #Gaussian filter ------------------------------
    elif f_type == 'gaussian':

        for i in range(n//2):
            G_hat[i] = np.exp( (-1.*(freq[i]*delta_t)**2) / 24.0 )

    #Spectral cutoff filter ------------------------
    elif f_type == 'cutoff':

        #Define cutoff frequency
        # f_c = (np.pi/delta_t)
        f_c = 1.0/delta_t

        #Assemble transfer function
        for i in range(n//2):
            if freq[i] >= f_c:
                G_hat[i] = 0.0
            else:
                G_hat[i] = 1.0

    else:
        print ('Invalid filter type!')
        raise SystemExit

    return G_hat

def filter_variable(u,G_hat):
    '''Filters the specified variable in time, using the
    transfer function G_hat, which was defined previously.'''

    #Length of array
    n = u.shape[0]

    #Define complex array
    f_u = np.zeros(n,dtype='complex128')

    #Take forward FFT
    f_u = fft(u[:])

    #Multiply by filter transfer function
    f_u[0:n//2] *= G_hat[:]
    f_u[n//2:] *= G_hat[::-1]

    #Inverse transform
    u_f = np.zeros(n,dtype='float64')
    u_f = ifft(f_u).astype('float64')

    #Return filtered variable
    return u_f

def calc_spectrum(u):
    ''' Calculates power spectral density of a given variable.
    u -> variable of interest
    freq -> array of frequencies
    '''
    #Number of points in timeseries
    n = u.shape[0]

    #Initialize arrays
    f_u = np.zeros(n,dtype='complex128') #FFT of u
    F_uu = np.zeros(n//2,dtype='float')  #Power spectral density

    #Calculate power spectral density
    f_u = fft(u)        #Forward FFT
    for i in range(n//2):
        F_uu[i] = np.real(f_u[i]*np.conj(f_u[i]))

    return F_uu


#xi derivitive ----------
def derivative(t1,t2,dx):
    dt = np.zeros(t1.shape[0])
    dtdxi = np.zeros(t1.shape[0])

    for i in range(t1.shape[0]):
        dt[i] = t2[i]-t1[i]
        dtdxi[i] = dt[i]/dx

    return(dtdxi)


#z derivitive ----------
def derivativez(t1,dz):
    dt = np.zeros(t1.shape[0])
    dtdz = np.zeros(t1.shape[0])

    for i in range(t1.shape[0]-1):
        dt[i] = t1[i+1]-t1[i]
        dtdz[i] = dt[i]/dz

    return(dtdz)


#Building GT ----------
delta_t = delta_x/(0.011) #Units are m/s
avgtemp = 18.788 #RTD 11!! (Time averaged, not an array, just a number)
therm = np.zeros(thermbiased.shape)

for k in range(11):
    therm[k,:] = retempbias(thermbiased[k,:],avgtemp)

n = therm.shape[1]
freq = np.linspace(1,n,n)/therm[0,-1]

#3-point filter data
therm13 = filter3pnt(therm[1,:], therm[2,:], therm[3,:])
therm24 = filter3pnt(therm[2,:], therm[3,:], therm[4,:])
therm35 = filter3pnt(therm[3,:], therm[4,:], therm[5,:])
therm46 = filter3pnt(therm[4,:], therm[5,:], therm[6,:])
therm57 = filter3pnt(therm[5,:], therm[6,:], therm[7,:])
therm80 = filter3pnt(therm[8,:], therm[9,:], therm[10,:])

#time filter date
f_type='box'
#f_type='gaussian'
#f_type='cutoff'
G_hat = create_transfer_function(freq,delta_t,f_type)
theta13 = filter_variable(therm13[:],G_hat)
theta24 = filter_variable(therm24[:],G_hat)
theta35 = filter_variable(therm35[:],G_hat)
theta46 = filter_variable(therm46[:],G_hat)
theta57 = filter_variable(therm57[:],G_hat)
theta80 = filter_variable(therm80[:],G_hat)

#x derivative
dxdt1324 = derivative(theta13,theta24,delta_x)
dxdt2435 = derivative(theta24,theta35,delta_x)
dxdt3546 = derivative(theta35,theta46,delta_x)
dxdt4657 = derivative(theta46,theta57,delta_x)

#y derivatie
dydt = derivative(theta35,theta80,delta_x)

#z derivative
time = thermbiased[0,1]-thermbiased[0,0]
v=1 #Need speed in Pi Chamber!

dz=v/time

dzdt13 = derivativez(theta13,dz)
dzdt24 = derivativez(theta24,dz)
dzdt35 = derivativez(theta35,dz)
dzdt46 = derivativez(theta46,dz)
dzdt57 = derivativez(theta57,dz)
dzdt80 = derivativez(theta80,dz)


#Add them together and multiply by delta^2

num=dxdt3546.shape[0]
tau=np.zeros(num)
#i=7
for i in range(num):
    tau[i] = (delta_x)**2*(dxdt3546[i]**2+dydt[i]**2+dzdt35[i]**2)

#print(tau)

#plt.plot(thermbiased[0,:],tau)
#Saving data ----------

#'''
file = open('Box/GT_20220720_Array_Full_15K_35mmSpacing.txt', 'w')
#file.write(tau)
file.writelines("% s\n" % data for data in tau)
file.close()
#'''





