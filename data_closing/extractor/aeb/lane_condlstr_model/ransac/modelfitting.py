import numpy as np
import math
# import pandas as pd
from matplotlib import pyplot as plt
import math


class RansacModel:

    def __init__(self, curve_fitting_model):
        self.curve_fitting_model = curve_fitting_model
        self.model_coeff = None
        self.percent_fit = 0.0

    def predict(self, X):
        Y = self.model_coeff[0][0] * X * X + self.model_coeff[1][0] * X + self.model_coeff[2][0]
        return Y

    def fit(self, A, Y, num_sample, threshold):

        num_iterations = 20
        iterations_done = 0
        num_sample = 3

        max_inlier_count = 0
        best_model = None

        prob_outlier = 0.5
        desired_prob = 0.95

        total_data = np.column_stack((A, Y))  ## [ A | Y]
        original_data = total_data.copy()
        data_size = len(total_data)

        # Adaptively determining the number of iterations
        while num_iterations > iterations_done:

            if (original_data.shape[0] > 10):
                gap = original_data.shape[0] // 3
                total_data1 = original_data[:gap, :].copy()
                total_data2 = original_data[:gap + gap, :].copy()
                total_data3 = original_data[gap + gap:, :].copy()
                np.random.shuffle(total_data1)
                np.random.shuffle(total_data2)
                np.random.shuffle(total_data3)
                sample_data1 = total_data1[:1, :]
                sample_data2 = total_data2[:1, :]
                sample_data3 = total_data3[:1, :]
                sample_data = np.concatenate([sample_data1, sample_data2, sample_data3], axis=0)
                a = 1
            else:
                # shuffle the rows and take the first 'num_sample' rows as sample data
                np.random.shuffle(total_data)
                sample_data = total_data[:num_sample, :]

            estimated_model = self.curve_fitting_model.fit(sample_data[:, :-1], sample_data[:, -1:])  ## [a b c]

            # count the inliers within the threshold
            y_cap = A.dot(estimated_model)
            err = np.abs(Y - y_cap.T)
            # the farther away the threshold is smaller
            pt_num = Y.shape[0]
            if pt_num < 10:
                factor = 1.0
            elif pt_num >= 10 and pt_num < 20:
                factor = 1.5
            elif pt_num >= 20 and pt_num < 30:
                factor = 1.75
            else:
                factor = 2.0
            factor = 1.0
            thresholds = np.linspace(threshold, threshold / factor, num=pt_num, endpoint=True)
            # inlier_count = np.count_nonzero(err < threshold)
            inlier_count = np.count_nonzero(err < thresholds)

            # check for the best model
            if inlier_count > max_inlier_count:
                max_inlier_count = inlier_count
                best_model = estimated_model
                self.percent_fit = inlier_count / data_size
                if self.percent_fit > desired_prob:
                    break

            # prob_outlier = 1 - inlier_count / data_size
            # print('# inliers:', inlier_count)
            # print('# prob_outlier:', prob_outlier)
            # num_iterations = math.log(1 - desired_prob) / math.log(1 - (1 - prob_outlier) ** num_sample)
            iterations_done = iterations_done + 1

            # print('# s:', iterations_done)
            # print('# n:', num_iterations)
            # print('# max_inlier_count: ', max_inlier_count)

        if self.percent_fit > 0.8:
            self.model_coeff = best_model
            return best_model
        else:
            return None


class LinearLeastSqaureModel:
    def fit(self, A, Y):
        A_transpose = A.transpose()
        ATA = A_transpose.dot(A)
        ATY = A_transpose.dot(Y)
        # model = (np.linalg.inv(ATA)).dot(ATY) ## For a linear eq. AP = Y to solve a least sqaure problem,  P = (inverse(A'A))(A'Y)
        model = (np.linalg.pinv(ATA)).dot(ATY)
        return model


def fit_curve(data):
    x_values = np.array(data['x'])
    y_values = np.array(data['y'])

    """
    Based on the data the equation that is required is: ax^2 + bx + c = y
    So, we need to define matrices:
     1. A with columns [x^2  x  1]
     2. P = [a b c]*   (* = transpose)
     3. Y
    So that we will be finding the solution for the equation AP = Y
    """
    x_sq = np.power(x_values, 2)

    ## A = [x^2  x  1]
    A = np.stack((x_sq, x_values, np.ones((len(x_values)), dtype=int)), axis=1)
    threshold = np.std(
        y_values) / 2  # this can be tuned to sd/3 or sd/5 for various curves and better consistent results as a result of random sampling

    # Instantiating the linear least sqaure model
    linear_ls_model = LinearLeastSqaureModel()
    linear_ls_model_estimate = linear_ls_model.fit(A, y_values)
    linear_model_y = A.dot(linear_ls_model_estimate)

    # Instantiating the ransac model
    ransac_model = RansacModel(linear_ls_model)
    ransac_model_estimate = ransac_model.fit(A, y_values, 3, threshold)
    ransac_model_y = A.dot(ransac_model_estimate)
    Y = ransac_model.predict(x_values)

    return linear_model_y, ransac_model_y


def fit_lane_curve(x_values, y_values, thre=6):
    """
    Based on the data the equation that is required is: ax^2 + bx + c = y
    So, we need to define matrices:
     1. A with columns [x^2  x  1]
     2. P = [a b c]*   (* = transpose)
     3. Y
    So that we will be finding the solution for the equation AP = Y
    """
    x_sq = np.power(x_values, 2)

    ## A = [x^2  x  1]
    A = np.stack((x_sq, x_values, np.ones((len(x_values)), dtype=int)), axis=1)
    threshold = thre  # np.std(y_values) / 2  # this can be tuned to sd/3 or sd/5 for various curves and better consistent results as a result of random sampling
    thr2shold = np.std(y_values)
    # Instantiating the linear least sqaure model
    linear_ls_model = LinearLeastSqaureModel()

    # Instantiating the ransac model
    ransac_model = RansacModel(linear_ls_model)
    ransac_model_estimate = ransac_model.fit(A, y_values, 3, threshold)
    if ransac_model_estimate is None:
        return None

    return ransac_model_estimate


if __name__ == '__main__':
    # reading the values
    df1 = pd.read_csv('data_1.csv')
    df2 = pd.read_csv('data_2.csv')

    ls_model_y1, ransac_model_y1 = fit_curve(df1)
    ls_model_y2, ransac_model_y2 = fit_curve(df2)

    fig, (ax1, ax2) = plt.subplots(1, 2)

    ax1.set_title('Dataset-1')
    ax1.scatter(df1['x'], df1['y'], marker='o', color=(0, 1, 0), label='data points')
    ax1.plot(df1['x'], ls_model_y1, color='red', label='Least sqaure model')
    ax1.plot(df1['x'], ransac_model_y1, color='blue', label='Ransac model')
    ax1.set(xlabel='x-axis', ylabel='y-axis')
    ax1.legend()

    ax2.set_title('Dataset-1')
    ax2.scatter(df2['x'], df2['y'], marker='o', color=(0, 1, 0), label='data points')
    ax2.plot(df2['x'], ls_model_y2, color='red', label='Least sqaure model')
    ax2.plot(df2['x'], ransac_model_y2, color='blue', label='Ransac model')
    ax2.set(xlabel='x-axis', ylabel='y-axis')
    ax2.legend()

    plt.show()


