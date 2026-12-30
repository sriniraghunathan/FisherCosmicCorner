#
import numpy as np, sys, os, copy, scipy as sc
import astropy
from astropy import constants as const
from astropy import units as u
from astropy import coordinates as coord
from pylab import *
import copy


def get_mod_param_names(param_name):

    param_names_dict = {'a_s': 'As', 'as': 'As',                        
                        'omega_m': 'omegam', 
                        'omega_c_h2': 'omch2', 
                        'omega_b_h2': 'ombh2', 
                        'omega_b': 'omegab', 
                        'omega_c': 'omegac', 
                        'n_s': 'ns', 
                        'w_0': 'ws', 
                        'w_a': 'wa', 
                        }

    if param_name in param_names_dict:
        return param_names_dict[param_name]
    else:
        return param_name


def format_axis(ax, fx, fy, maxxloc=None, maxyloc = None):
    """
    function to format axis fontsize.


    Parameters
    ----------
    ax: subplot axis.
    fx: fontsize for xaxis.
    fy: fontsize for yaxis.
    maxxloc: total x ticks.
    maxyloc: total y ticks.

    Returns
    -------
    formatted axis "ax".
    """
    for label in ax.get_xticklabels(): label.set_fontsize(fx)
    for label in ax.get_yticklabels(): label.set_fontsize(fy)
    if maxyloc is not None:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=maxxloc))
    if maxxloc is not None:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=maxxloc))

    return ax

def convert_param_to_latex(param):
    greek_words_small = ['alpha', 'beta', 'gamma', 'delta', 'epsilon', 'zeta', 'eta', 'theta', 'iota', 'kappa', 
                        'lambda', 'mu', 'nu', 'omicron', 'pi', 'rho', 'sigma', 'tau', 'upsilon', 'phi', 'chi', 'psi', 'omega']
    greek_words_captial = [w.capitalize() for w in greek_words_small]
    greek_words = greek_words_small + greek_words_captial
    math_words = ['z']

    tmp_param_split = param.split('_')
    if len( tmp_param_split ) == 1:
        latex_param = r'$%s$' %(param)
    else:
        tmpval = tmp_param_split[0]
        if tmpval in greek_words:
            tmpval = '\%s' %(tmpval)
        latex_param = '%s' %(tmpval)
        braces_arr = ''
        for tmpval in tmp_param_split[1:]:
            if tmpval in greek_words:
                tmpval = '\%s' %(tmpval)
            if tmpval in math_words:
                latex_param = '%s_{%s' %(latex_param, tmpval)
            else:
                latex_param = '%s_{\\rm %s' %(latex_param, tmpval)
            braces_arr = '%s}' %(braces_arr)
        latex_param = '%s%s' %(latex_param, braces_arr)
        latex_param  = r'$%s$' %(latex_param)

    return latex_param

def get_latex_param_str(param):
    params_str_dic= {\
    'norm_YszM': r'${\rm log}(Y_{\ast})$', 'alpha_YszM': r'$\alpha_{_{Y}}$',\
    'beta_YszM': r'$\beta_{_{Y}}$', 'gamma_YszM': r'$\gamma_{_{Y}}$', \
    'alpha': r'$\eta_{\rm v}$', 'sigma_8': r'$\sigma_{\rm 8}$', \
    'one_minus_hse_bias': r'$1-b_{\rm SZ}$', 
    'omega_m': r'$\Omega_{\rm m}$', 'omegam': r'$\Omega_{\rm m}$', \
    'h0':r'$h$', 'm_nu':r'$\sum m_{\nu}$ [eV]', \
    'ombh2': r'$\Omega_{b}h^{2}$', 'omch2': r'$\Omega_{c}h^{2}$', 'omega_lambda': r'$\Omega_{\Lambda}$',
    'omega_b_h2': r'$\Omega_{b}h^{2}$', 'omega_c_h2': r'$\Omega_{c}h^{2}$',
    'omega_k': r'$\Omega_{k}$',
    'w0': r'$w_{0}$', 'wa': r'$w_{a}$', \
    'tau': r'$\tau_{\rm re}$', 
    'As': r'$A_{\rm s}$', 
    'logA': r'{\rm ln}($10^{10} A_{\rm s}$)',
    #'As': r'log$A_{\rm s}$', 
    'ns': r'$n_{\rm s}$', 'neff': r'$N_{\rm eff}$', 'Neff': r'$N_{\rm eff}$', \
    'mnu': r'$\sum m_{\nu}$ [eV]', 'thetastar': r'$\theta_{\ast}$', 'theta_s_1e2': r'$100 \theta_{\ast}$', \
    'h': r'$h$', 'omk': r'$\Omega_{k}$', 'ws': r'$w_{0}$', \
    'w_0': r'$w_{0}$', 'w_a': r'$w_{a}$', \
    'yhe': r'$Y_{P}$','nnu': r'N$_{\rm eff}$','omegak': r'$\Omega_{k}$',\
    'w': r'$w_{0}$', 'nrun': r'$n_{run}$', 'Aphiphi':r'$A^{\phi\phi}$', \
    'nnu': r'$N_{\rm eff}$', 'H0': r'$H_0$', \
    #adding more
    'a_s': r'$A_{\rm s}$', 'h': r'$h$', 'n_s': r'$n_{\rm s}$', \
    'omega_m': r'$\Omega_{m}$', 'omega_cdm': r'$\Omega_{m}$', 
    'omega_b': r'$\Omega_{b}$', 'omegab': r'$\Omega_{b}$',\
    #SNe
    'M': r'$M$', 'alpha': r'$\alpha$', 'beta': r'$\beta$',\
    }

    if param not in params_str_dic:
        return convert_param_to_latex(param)
    else:
        return params_str_dic[param]

def get_gaussian(mean, sigma, minx, maxx, delx = None):

    if delx is None: 
        delx = (maxx - minx)/1000000.

    ##print(mean, sigma, minx, maxx, delx)#; sys.exit()
    x = np.arange(minx, maxx, delx)

    #return x, 1./(2*np.pi*sigma)**0.5 * np.exp( -(x - mean)**2. / (2 * sigma**2.)  )
    return x, np.exp( -(x - mean)**2. / (2 * sigma**2.)  )

def get_ellipse_specs(COV, howmanysigma = 1):
    """
    Refer https://arxiv.org/pdf/0906.4123.pdf
    """
    assert COV.shape == (2,2)
    confsigma_dic = {1:2.3, 2:6.17, 3: 11.8}

    sig_x2, sig_y2 = COV[0,0], COV[1,1]
    sig_xy = COV[0,1]
    
    t1 = (sig_x2 + sig_y2)/2.
    t2 = np.sqrt( (sig_x2 - sig_y2)**2. /4. + sig_xy**2. )
    
    a2 = t1 + t2
    b2 = t1 - t2

    a = np.sqrt(abs(a2))
    b = np.sqrt(abs(b2))

    t1 = 2 * sig_xy
    t2 = sig_x2 - sig_y2
    theta = np.arctan2(t1,t2) / 2.
    
    alpha = np.sqrt(confsigma_dic[howmanysigma])
    
    #return (a*alpha, b*alpha, theta)
    return (a*alpha, b*alpha, theta, alpha*(sig_x2**0.5), alpha*(sig_y2**0.5))


def make_triangle_plot(F_dic, tr, tc, param_names, param_values_dict, desired_params_to_plot, one_or_two_sigma = 1, fix_axis_range_to_xxsigma = 5., fsval = 12, ncol = 2, noofticks = 4, color_dic = None, ls_dic = None, lw_dic = None, show_one_sigma_lab = True, use_percent = False, bias_dic = None, sort_alphabetical = False, mark_fid_lines = True, filled = False):

    """
    F_dic: Fisher matrix dictionary with experiment names as keys.
    tr: total rows.
    tc: total rows.
    param_values_dict: dictionary containing Fiducial values of cosmological parameters.
    desired_params_to_plot: parameters to be plotted.
    one_or_two_sigma: one or two or three or XX sigma region to be shown. Default is 1\sigma.
    fix_axis_range_to_xxsigma: x and y limits of axis will be fixed to xx\sigma. Default is 5\sigma.
    fsval: fontsize.
    noofticks: noofticks on axis.
    color_dic: Colours to be used for different experiments. If None, choose it automatically.
    ls_dic: line style for experiments. If None, we will use "-".
    lw_dic: line width for experiments. If None, we will use 1..
    lwval: Line width.
    show_one_sigma_lab: If True, parameter errors will be reported on 1d posteriors.
    use_percent: If True, then parameter errors will be reported as per cent on 1d posteriors.
    bias_dic: Bias on parameters. Not used for 3G forecasting paper. Defualt is None.
    """

    import matplotlib.patches as patches
    import warnings, matplotlib.cbook
    warnings.filterwarnings('ignore', category=matplotlib.cbook.mplDeprecation)

    ################################################
    ################################################
    #pick colours
    if color_dic is None:
        color_arr = ['navy', 'darkgreen', 'goldenrod', 'orangered', 'darkred']
        color_dic = {}
        for expcntr, expname in enumerate( F_dic ):
            color_dic[expname] = color_arr[expcntr]

    #linestyles
    if ls_dic is None:
        ls_dic = {}
        for expname in F_dic:
            ls_dic[expname] = '-'

    #linewidths
    if lw_dic is None:
        lw_dic = {}
        for expname in F_dic:
            lw_dic[expname] = 1.
    param_names_to_plot = []
    cosmo_param_pl_chars_dict = {}
    pcntr_for_plotting = 1
    if sort_alphabetical:
        for pp in sorted( desired_params_to_plot ):
            param_names_to_plot.append(pp)
            cosmo_param_pl_chars_dict[pp] = pcntr_for_plotting
            pcntr_for_plotting += 1
    else:
        for pp in desired_params_to_plot:
            param_names_to_plot.append(pp)
            cosmo_param_pl_chars_dict[pp] = pcntr_for_plotting
            pcntr_for_plotting += 1

    totparamstoplot = len(param_names_to_plot)
    diag_matrix = np.arange( totparamstoplot**2 ).reshape((totparamstoplot, totparamstoplot)) + 1
    ##print(diag_matrix); sys.exit()


    sbpl_locs_dic = {}
    for p1 in param_names_to_plot:
        for p2 in param_names_to_plot:
            sbpl_locs_dic[(p1,p2)] = cosmo_param_pl_chars_dict[p1] + ((cosmo_param_pl_chars_dict[p2]-1) * totparamstoplot)

    ##print(sbpl_locs_dic); sys.exit()

    cov_dic = {}
    for expcntr, exp in enumerate( F_dic ):
        F_mat = F_dic[exp]
        exp_cov = np.linalg.inv(F_mat)
        ##print(np.diag(exp_cov)[:10]); 
        ##exp_cov = sc.linalg.pinv(F_mat)
        ##print(np.diag(exp_cov)[:10]); sys.exit()
        cov_dic[exp] = exp_cov

    widthvalues_for_axis_limits = {} #used later to fix axis ranges
    for pcntr1, p1 in enumerate( param_names ):
        widthvalues_for_axis_limits[p1] = 0.
        for pcntr2, p2 in enumerate( param_names ):        

            if p1 not in desired_params_to_plot or p2 not in desired_params_to_plot: continue
            '''
            if p1 in fix_params or p2 in fix_params: continue
            '''

            sbpl = sbpl_locs_dic[(p1,p2)]
            if sbpl not in np.tril(diag_matrix): continue

            cov_inds_to_extract = [(pcntr1, pcntr1), (pcntr1, pcntr2), (pcntr2, pcntr1), (pcntr2, pcntr2)]

            #fiducial values
            x = param_values_dict[p1]
            y = param_values_dict[p2]

            #x and y extents; \eplison_x and \epsilon_y for 1d Posteriors.
            deltax, deltay = 5*x, 5*y #some large range
            ##epsilon_x, epsilon_y = abs(x/10000.), abs(y/10000.) #for Gaussian 1d curve.
            if x == 0:
                deltax = 20.
            if y == 0:
                deltay = 20.
            x1, x2 = x - deltax, x + deltax
            y1, y2 = y - deltay, y + deltay

            if fix_axis_range_to_xxsigma is not None:
                x1, x2 = x - deltax*fix_axis_range_to_xxsigma*3, x + deltax*fix_axis_range_to_xxsigma*3
                y1, y2 = y - deltay*fix_axis_range_to_xxsigma*3, y + deltay*fix_axis_range_to_xxsigma*3
            else:
                x1, x2 = x - deltax, x + deltax
                y1, y2 = y - deltay, y + deltay

            #latex parameter labels
            p1str = get_latex_param_str(p1)
            p2str = get_latex_param_str(p2)

            ###print(p1, p2, p1str, p2str)

            #create subplot first
            ax = subplot(tr, tc, sbpl)#, aspect = 'equal')

            if sbpl<=(tr*(tc-1)):
                setp(ax.get_xticklabels(), visible=False)
            else:
                xlabel(p1str, fontsize = fsval);

            if ((sbpl-1)%tc == 0) and totparamstoplot>1 and sbpl!= 1:
                ylabel(p2str, fontsize = fsval);
            else:
                setp(ax.get_yticklabels(), visible=False)

            #print(p1, p2, sbpl)
            """
            for expcntr, exp in enumerate( F_dic ):

                F_mat = F_dic[exp]
                #exp_COV = sc.linalg.pinv(F_mat)
                ##print(F_mat); sys.exit()
                exp_COV = np.linalg.inv(F_mat)
                print(np.diag(exp_COV))
                ###print( exp_COV )
            """
            for expcntr, exp in enumerate( cov_dic ):

                exp_COV = cov_dic[exp]
                ##print( np.diag(exp_COV) ); sys.exit()
                
                #cov_extract = np.asarray( [exp_COV[ii] for ii in cov_inds_to_extract] ).reshape((2,2))
                cov_extract = []
                for ii in cov_inds_to_extract:
                    cov_extract.append(exp_COV[ii])
                cov_extract = np.asarray( cov_extract ).reshape((2,2))
                ###print(np.diag(exp_COV)[:10]); sys.exit()

                #if np.sum(cov_extract)<=1e-20: print(p1,p2, cov_extract); continue
                #print(p1, p2, cov_extract)

                colorval = color_dic[exp]
                lsval = ls_dic[exp]
                lwval = lw_dic[exp]
                alphaarr = [0.8, 0.3]
                for ss in range(one_or_two_sigma):

                    if p1 == p2:

                        widthval = cov_extract[0,0]**0.5##/2.35
                        ###print(p1, cov_extract); sys.exit()
                        ##print(p1, x1, x2)
                        hor, ver = get_gaussian(x, widthval, x1, x2)#, epsilon_x)

                        #labval = r'%.4f' %(widthval)
                        labval = None
                        if show_one_sigma_lab:
                            if bias_dic is not None:
                                #labval = r'%.3g (%.2g$\sigma$)' %(widthval, bias_dic[p1][1]/widthval)
                                labval = r'%.2g$\sigma$ shift' %(bias_dic[p1][1]/widthval)
                                ###print(labval); sys.exit()
                                #print(p1, labval, bias_dic[p1], widthval)
                            else:
                                widthval_for_label = widthval
                                if abs(x)>0. and use_percent:
                                    labval = r'%.3f\%%' %(100. * abs(widthval_for_label/x))
                                else:
                                    labval = r'%.3g' %(widthval_for_label)

                        #print(labval)
                        if totparamstoplot==1 and exp_dic is not None:
                            labval = r'%s: %s' %(exp_dic[exp][0], labval)
                        plot(hor, ver, color = colorval, lw = lwval, label = labval, ls = lsval)
                        if mark_fid_lines and expcntr == 0:
                            axvline(x, lw = 0.5, color = 'gray')
                        if ss == 0:
                            legend(loc = 4, framealpha = 1, fontsize = fsval-2, ncol = ncol, edgecolor = 'None', handletextpad=0.5, handlelength = 1.3, numpoints = 1, columnspacing = 0.8)

                        xlim(x1, x2)
                        ylim(0., 1.)
                        title(p1str, fontsize = fsval+2);

                        if p1 in widthvalues_for_axis_limits:
                            widthvalues_for_axis_limits[p1] = max(widthvalues_for_axis_limits[p1], widthval)

                        tick_params(axis='y', which = 'both', length = 0., width = 0.)
                        setp(ax.get_yticklabels(), visible=False); 
                    else:

                        Ep = get_ellipse_specs(cov_extract, howmanysigma = ss + 1)
                        widthval, heightval = Ep[0], Ep[1]

                        #if widthval<=1e-10 or heightval<=1e-10: continue
                        #print(widthval, heightval, p1, p2)
                        ellipse = patches.Ellipse(xy=[x,y], width=2.*widthval, height=2.*heightval, angle=np.degrees(Ep[2]))

                        ax.add_artist(ellipse)
                        ellipse.set_clip_box(ax.bbox)
                        if filled:
                            ellipse.set_facecolor(colorval)
                        else:
                            ellipse.set_facecolor('None')
                        ellipse.set_edgecolor(colorval)
                        ellipse.set_linewidth(lwval)
                        ellipse.set_linestyle(lsval)
                        ellipse.set_alpha(alphaarr[ss])

                        if mark_fid_lines and expcntr == 0:
                            axvline(x, lw = 0.5, color = 'gray')
                            axhline(y, lw = 0.5, color = 'gray')

                        xlim(x1, x2)
                        ylim(y1, y2)

                        '''
                        if exp.find('bias') == -1:
                            axhline(y, lw = 0.1);axvline(x, lw = 0.1)
                        '''
            if noofticks is not None:
                ax.xaxis.set_major_locator(MaxNLocator(nbins=noofticks))
                ax.yaxis.set_major_locator(MaxNLocator(nbins=noofticks))

            for label in ax.get_xticklabels(): label.set_fontsize(fsval-3.5)
            for label in ax.get_yticklabels(): label.set_fontsize(fsval-3.5)

            if (0):
                grid(True, which='major', axis = 'x', lw = 0.5, alpha = 0.1)
                grid(True, which='major', axis = 'y', lw = 0.5, alpha = 0.1)
    
    #set axis limits now based on widths obtained
    ##print(widthvalues_for_axis_limits); ##sys.exit()
    if fix_axis_range_to_xxsigma is not None:
        for pcntr1, p1 in enumerate( param_names ):
            for pcntr2, p2 in enumerate( param_names ):
                if p1 not in desired_params_to_plot or p2 not in desired_params_to_plot: continue
                #if p1 in fix_params or p2 in fix_params: continue
                ##if (not show_diagonal) and p1 == p2: continue
                sbpl = sbpl_locs_dic[(p1,p2)]                            
                if sbpl not in np.tril(diag_matrix): continue
                deltax, deltay = widthvalues_for_axis_limits[p1], widthvalues_for_axis_limits[p2]
                if deltax == 0. and deltay == 0.: continue
                '''
                x, deltax = param_dict[p1]
                y, deltay = param_dict[p2]
                '''
                x = param_values_dict[p1]
                y = param_values_dict[p2]
                x1, x2 = x - deltax*fix_axis_range_to_xxsigma, x + deltax*fix_axis_range_to_xxsigma
                y1, y2 = y - deltay*fix_axis_range_to_xxsigma, y + deltay*fix_axis_range_to_xxsigma
                ##if p1 == p2: print(widthvalues_for_axis_limits[p1], x, x1, x2)
                ax = subplot(tr, tc, sbpl)#, aspect = 'equal')
                xlim(x1, x2)
                if p1 != p2:
                    ylim(y1, y2)

    return color_dic, ls_dic

def make_two_params_ellipse_plot(F_dic, tr, tc, param_names, param_values_dict, desired_params_to_plot, one_or_two_sigma = 1, fix_axis_range_to_xxsigma = 5., fsval = 12, ncol = 1, noofticks = 4, color_dic = None, ls_dic = None, lw_dic = None, show_one_sigma_lab = True, sort_alphabetical = False, mark_fid_lines = True, filled = False, label_dic = None, ax = None):

    assert len(desired_params_to_plot) == 2

    """
    F_dic: Fisher matrix dictionary with experiment names as keys.
    tr: total rows.
    tc: total rows.
    param_values_dict: dictionary containing Fiducial values of cosmological parameters.
    desired_params_to_plot: parameters to be plotted.
    one_or_two_sigma: one or two or three or XX sigma region to be shown. Default is 1\sigma.
    fix_axis_range_to_xxsigma: x and y limits of axis will be fixed to xx\sigma. Default is 5\sigma.
    fsval: fontsize.
    noofticks: noofticks on axis.
    color_dic: Colours to be used for different experiments. If None, choose it automatically.
    ls_dic: line style for experiments. If None, we will use "-".
    lw_dic: line width for experiments. If None, we will use 1..
    lwval: Line width.
    show_one_sigma_lab: If True, parameter errors will be reported on 1d posteriors.
    use_percent: If True, then parameter errors will be reported as per cent on 1d posteriors.
    bias_dic: Bias on parameters. Not used for 3G forecasting paper. Defualt is None.
    """

    import matplotlib.patches as patches
    import warnings, matplotlib.cbook
    warnings.filterwarnings('ignore', category=matplotlib.cbook.mplDeprecation)

    ################################################
    ################################################
    #pick colours
    if color_dic is None:
        color_arr = ['navy', 'darkgreen', 'goldenrod', 'orangered', 'darkred']
        color_dic = {}
        for expcntr, expname in enumerate( F_dic ):
            color_dic[expname] = color_arr[expcntr]

    #linestyles
    if ls_dic is None:
        ls_dic = {}
        for expname in F_dic:
            ls_dic[expname] = '-'

    #linewidths
    if lw_dic is None:
        lw_dic = {}
        for expname in F_dic:
            lw_dic[expname] = 1.

    widthvalues_for_axis_limits = {} #used later to fix axis ranges

    p1, p2 = desired_params_to_plot    
    widthvalues_for_axis_limits[p1] = 0.
    pcntr1 = np.where( param_names == p1 )[0]
    pcntr2 = np.where( param_names == p2 )[0]
    cov_inds_to_extract = [(pcntr1, pcntr1), (pcntr1, pcntr2), (pcntr2, pcntr1), (pcntr2, pcntr2)]

    #fiducial values
    x = param_values_dict[p1]
    y = param_values_dict[p2]

    #x and y extents; \eplison_x and \epsilon_y for 1d Posteriors.
    deltax, deltay = 5*x, 5*y #some large range
    ##epsilon_x, epsilon_y = abs(x/10000.), abs(y/10000.) #for Gaussian 1d curve.
    if x == 0:
        deltax = 20.
    if y == 0:
        deltay = 20.
    x1, x2 = x - deltax, x + deltax
    y1, y2 = y - deltay, y + deltay

    if fix_axis_range_to_xxsigma is not None:
        x1, x2 = x - deltax*fix_axis_range_to_xxsigma*3, x + deltax*fix_axis_range_to_xxsigma*3
        y1, y2 = y - deltay*fix_axis_range_to_xxsigma*3, y + deltay*fix_axis_range_to_xxsigma*3
    else:
        x1, x2 = x - deltax, x + deltax
        y1, y2 = y - deltay, y + deltay

    #latex parameter labels
    p1str = get_latex_param_str(p1)
    p2str = get_latex_param_str(p2)

    #create subplot first
    xlabel(p1str, fontsize = fsval);
    ylabel(p2str, fontsize = fsval);

    #print(p1, p2, sbpl)
    widthvalues_for_axis_limits = {p1: 0., p2 : 0.}
    if ax is None: ax = subplot(111)
    for expcntr, exp in enumerate( F_dic ):

        F_mat = F_dic[exp]
        #exp_COV = sc.linalg.pinv(F_mat)
        ##print(F_mat); sys.exit()
        exp_COV = np.linalg.inv(F_mat)
        ###print( exp_COV )

        #cov_extract = np.asarray( [exp_COV[ii] for ii in cov_inds_to_extract] ).reshape((2,2))
        cov_extract = []
        for ii in cov_inds_to_extract:
            cov_extract.append(exp_COV[ii])
        cov_extract = np.asarray( cov_extract ).reshape((2,2))
        p1_error, p2_error = np.diag(cov_extract)**0.5
        widthvalues_for_axis_limits[p1] = max(widthvalues_for_axis_limits[p1], p1_error)
        widthvalues_for_axis_limits[p2] = max(widthvalues_for_axis_limits[p2], p2_error)

        colorval = color_dic[exp]
        lsval = ls_dic[exp]
        lwval = lw_dic[exp]
        alphaarr = [0.8, 0.3]
        for ss in range(one_or_two_sigma):

            Ep = get_ellipse_specs(cov_extract, howmanysigma = ss + 1)
            widthval, heightval = Ep[0], Ep[1]

            #if widthval<=1e-10 or heightval<=1e-10: continue
            #print(widthval, heightval, p1, p2)
            ellipse = patches.Ellipse(xy=[x,y], width=2.*widthval, height=2.*heightval, angle=np.degrees(Ep[2]))

            ax.add_artist(ellipse)
            ellipse.set_clip_box(ax.bbox)
            if filled:
                ellipse.set_facecolor(colorval)
            else:
                ellipse.set_facecolor('None')
            ellipse.set_edgecolor(colorval)
            ellipse.set_linewidth(lwval)
            ellipse.set_linestyle(lsval)
            ellipse.set_alpha(alphaarr[ss])

            if mark_fid_lines and expcntr == 0:
                axvline(x, lw = 0.5, color = 'gray')
                axhline(y, lw = 0.5, color = 'gray')

            if show_one_sigma_lab:
                #labval = r'%s: $\sigma(%s) = %.3g' %(p1_error)
                labval = r'%.3g, %.3g' %(p1_error, p2_error)
                if label_dic is not None:
                    labval = r'%s: %s' %(label_dic[exp], labval)

                plot([], [], color = colorval, lw = lwval, label = labval, ls = lsval)

            ##xlim(x1, x2); ylim(y1, y2)
        if ss == 0 and show_one_sigma_lab:
            leg_title = r'$\sigma$(%s), $\sigma$(%s):' %(p1str, p2str)
            print(leg_title)
            leg = legend(loc = 1, framealpha = 1, fontsize = fsval-2, ncol = ncol, edgecolor = 'None', 
                handletextpad=0.5, handlelength = 1.3, numpoints = 1, columnspacing = 0.8, 
                title = leg_title, title_fontsize = fsval +2,
                )
            leg._legend_box.align = 'left'
        if (0):
            tx, ty = 0.8, 0.8
            tab_width, tab_height = 0.3, 0.3
            table_col_width = 0.3
            constraints_table = [p1_error, p2_error]
            col_labels = [p1str, p2str]
            table = ax.table(cellText=constraints_table, 
                #colLabels=col_labels, 
                cellLoc = 'center', 
                bbox = (tx, ty, tab_width, tab_height), 
                #cellColours = colors_table, 
                colWidths = table_col_width, 
                alpha = 1., 
                zorder = 100.,
                #edges = 'BT',
                )

    if noofticks is not None:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=noofticks))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=noofticks))

    for label in ax.get_xticklabels(): label.set_fontsize(fsval-3.5)
    for label in ax.get_yticklabels(): label.set_fontsize(fsval-3.5)

    if (0):
        grid(True, which='major', axis = 'x', lw = 0.5, alpha = 0.1)
        grid(True, which='major', axis = 'y', lw = 0.5, alpha = 0.1)

    #set axis limits now based on widths obtained
    ##print(widthvalues_for_axis_limits); ##sys.exit()
    if fix_axis_range_to_xxsigma is not None:
        deltax, deltay = widthvalues_for_axis_limits[p1], widthvalues_for_axis_limits[p2]
        x = param_values_dict[p1]
        y = param_values_dict[p2]
        x1, x2 = x - deltax*fix_axis_range_to_xxsigma, x + deltax*fix_axis_range_to_xxsigma
        y1, y2 = y - deltay*fix_axis_range_to_xxsigma, y + deltay*fix_axis_range_to_xxsigma
        ##if p1 == p2: print(widthvalues_for_axis_limits[p1], x, x1, x2)
        ax = subplot(111)#, aspect = 'equal')
        xlim(x1, x2)
        ylim(y1, y2)

    return color_dic, ls_dic

def get_kde(samples, xcol = None, ycol = None, p1 = None, p2 = None, xmin = None, xmax = None, ymin = None, ymax = None, xgridlen = 500, ygridlen = 500):

    from scipy.stats import gaussian_kde
    if xcol is None:
        assert p1 is not None and p2 is not None
        paramlist = None
        print(p1, p2)
        sys.exit()
    x, y = samples.samples[:, xcol], samples.samples[:, ycol]
    #counts, xedges, yedges = np.histogram2d(x, y, bins = 100)
    kde = gaussian_kde([x,y], bw_method='silverman')

    if xmin is None: xmin = x.min()
    if xmax is None: xmax = x.max()
    if ymin is None: ymin = y.min()
    if ymax is None: ymax = y.max()

    xarr = np.linspace(xmin, xmax, xgridlen)
    yarr = np.linspace(ymin, ymax, ygridlen)
    xgrid, ygrid = np.meshgrid(xarr, yarr)
    xy = np.vstack([xgrid.ravel(), ygrid.ravel()])
    zgrid = np.reshape(kde(xy).T, xgrid.shape)
    
    return xarr, yarr, xgrid, ygrid, zgrid

def make_contour(ax, xgrid, ygrid, zgrid, threshold_arr = [1, 2], filled = True, max_threshold = 1e4, alpha_arr = [0.3, 0.8], color_arr = ['darkgreen', 'darkgreen']):
    threshold_arr.append(max_threshold)
    level_arr = [np.mean(zgrid)+np.std(zgrid) * thresh for thresh in threshold_arr]
    if filled:
        which_contour = ax.contourf
    else:
        which_contour = ax.contour
    for cntr, (curr_level, curr_col, curr_alpha) in enumerate( zip( level_arr[:-1], color_arr, alpha_arr) ):
        which_contour(xgrid, ygrid, zgrid, levels = [curr_level, level_arr[cntr+1]], linewidths = 1., linestyles = ['-'], colors = [curr_col], alpha = curr_alpha)
        if filled:
            ax.contour(xgrid, ygrid, zgrid, levels = [curr_level, level_arr[cntr+1]], linewidths = 0.5, linestyles = '-', colors = [curr_col], alpha = curr_alpha)
    return ax
