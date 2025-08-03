import numpy as np
import tensorflow as tf
import tensorflow_addons as tfa
import sklearn
from copy import deepcopy
import category_encoders as ce
import pandas as pd
import math
from focal_loss import SparseCategoricalFocalLoss


class GradTree(tf.keras.Model):
    def __init__(self,
                 params,
                 args,
                 custom_initialization=None):  # New Param

        params.update(args)
        self.config = None

        super(GradTree, self).__init__()
        self.set_params(**params)

        # 新增：保存custom initialization信息供后续使用
        self.custom_initialization = custom_initialization
        self.use_custom_init = custom_initialization is not None

        if self.use_custom_init:
            print("🔧 GradTree: Custom initialization mode enabled")
            self._validate_custom_initialization()

#-----------------------------------------------------------------------------------------------------------------

    # 在 GradTree_OriginalCode.py 中新增方法
    def _validate_custom_initialization(self):
        """
        Validate that custom initialization matrices have correct format.

        This method ensures that matrices from our Tree-to-Parameters extractor
        are compatible with GradTree's internal expectations, catching format
        mismatches early in the process.
        """
        if not isinstance(self.custom_initialization, dict):
            raise ValueError("Custom initialization must be a dictionary")

        required_keys = ['I', 'T', 'L', 'M']
        missing_keys = [key for key in required_keys if key not in self.custom_initialization]
        if missing_keys:
            raise ValueError(f"Custom initialization missing required matrices: {missing_keys}")

        matrices = self.custom_initialization

        # Validate matrix types and basic properties
        for key, matrix in matrices.items():
            if not isinstance(matrix, np.ndarray):
                raise ValueError(f"Matrix {key} must be numpy array, got {type(matrix)}")

            if not np.all(np.isfinite(matrix)):
                raise ValueError(f"Matrix {key} contains non-finite values")

        # Validate activation mask properties
        M_matrix = matrices['M']
        if not np.all((M_matrix == 0) | (M_matrix == 1)):
            raise ValueError("Activation mask M must contain only 0.0 and 1.0 values")

        #print(f"✅ Custom initialization validation passed")
        #print(
        #    f"   Matrices shapes: I{matrices['I'].shape}, T{matrices['T'].shape}, L{matrices['L'].shape}, M{matrices['M'].shape}")

#-----------------------------------------------------------------------------------------------------------------

    @tf.function(jit_compile=True)
    def call(self, inputs, training):
        output = self.output_layer(inputs)

        if self.objective == 'regression' or self.objective == 'binary':
            result = tf.einsum('be->b', output)
        else:
            result = tf.einsum('bec->bc', output)

        if self.objective == 'regression' or self.objective == 'binary':
            result = tf.expand_dims(result, 1)

        return result

    def fit(self,
            X_train,
            y_train,
            X_val=None,
            y_val=None,
            **kwargs):

        # Bootstrap-then-Refine preprocessing bypass logic
        if hasattr(self, 'custom_initialization') and self.custom_initialization is not None:
            #print("🔧 GradTree: Using Bootstrap-then-Refine mode - bypassing internal preprocessing")

            # Convert to DataFrame if needed for consistency
            if not isinstance(X_train, pd.DataFrame):
                X_train = pd.DataFrame(X_train)
            if X_val is not None and not isinstance(X_val, pd.DataFrame):
                X_val = pd.DataFrame(X_val)

            # Set required attributes directly since preprocessing is skipped
            self.number_of_variables = X_train.shape[1]

            # Handle class information
            if self.objective == 'classification' or self.objective == 'binary':
                self.number_of_classes = len(np.unique(y_train))
                self.class_weights = sklearn.utils.class_weight.compute_class_weight(
                    class_weight='balanced', classes=np.unique(y_train), y=y_train
                )
                self.class_weight_dict = {}
                for i in range(self.number_of_classes):
                    self.class_weight_dict[i] = self.class_weights[i]
            else:
                self.number_of_classes = 1
                self.class_weights = np.ones_like(np.unique(y_train))
                self.class_weight_dict = None

            # Set target statistics for potential use
            self.mean = np.mean(y_train) if self.objective == 'regression' else 0
            self.std = np.std(y_train) if self.objective == 'regression' else 1

            # Use preprocessed data directly (already in [0,1] range from Stage 1)
            X_train_processed = X_train.values.astype(np.float32)
            X_val_processed = X_val.values.astype(np.float32) if X_val is not None else None

            #print(f"   ✅ Using preprocessed data: {X_train_processed.shape} features in [0,1] range")

            # Bootstrap-then-Refine mode optimizations for online learning
            bootstrap_refine_mode = True

            # Override training parameters for online mini-batch learning efficiency
            original_epochs = kwargs.get('epochs', self.epochs)
            if original_epochs > 5:  # Limit epochs for online learning
                kwargs['epochs'] = min(3, original_epochs)
                print(f"   🔄 Adjusted epochs from {original_epochs} to {kwargs['epochs']} for online learning")

            # Force single epoch if not specified (optimal for mini-batch online learning)
            if 'epochs' not in kwargs:
                kwargs['epochs'] = 1

            # Reduce verbosity for mini-batch training to avoid output spam
            if 'verbose' not in kwargs:
                kwargs['verbose'] = 0

        else:
            # Original GradTree preprocessing pipeline (unchanged)
            #print("🔧 GradTree: Using standard preprocessing pipeline")
            bootstrap_refine_mode = False

            low_cardinality_indices = []
            high_cardinality_indices = []
            num_columns = []

            if not isinstance(X_train, pd.DataFrame):
                X_train = pd.DataFrame(X_train)
            if X_val is not None and not isinstance(X_val, pd.DataFrame):
                X_val = pd.DataFrame(X_val)

            for column, column_index in enumerate(X_train.columns):
                if column_index in self.cat_idx:
                    if len(X_train.iloc[:, column_index].unique()) < 10:
                        low_cardinality_indices.append(column)
                    else:
                        high_cardinality_indices.append(column)
                else:
                    num_columns.append(column)

            self.encoder_loo = ce.LeaveOneOutEncoder(cols=high_cardinality_indices)
            if self.objective == 'regression':
                self.mean = np.mean(y_train)
                self.std = np.std(y_train)
                self.encoder_loo.fit(X_train, (y_train - self.mean) / self.std)
            else:
                self.encoder_loo.fit(X_train, y_train)
            X_train = self.encoder_loo.transform(X_train)
            if X_val is not None:
                X_val = self.encoder_loo.transform(X_val)

            self.encoder_ohe = ce.OneHotEncoder(cols=low_cardinality_indices)
            self.encoder_ohe.fit(X_train)
            X_train = self.encoder_ohe.transform(X_train)
            if X_val is not None:
                X_val = self.encoder_ohe.transform(X_val)

            self.median_train = X_train.median(axis=0)
            X_train = X_train.fillna(self.median_train)
            if X_val is not None:
                X_val = X_val.fillna(self.median_train)

            self.cat_columns_preprocessed = []
            for column, column_index in enumerate(X_train.columns):
                if column not in num_columns:
                    self.cat_columns_preprocessed.append(column_index)

            quantile_noise = 1e-4
            quantile_train = np.copy(X_train.values).astype(np.float64)
            np.random.seed(42)
            stds = np.std(quantile_train, axis=0, keepdims=True)
            noise_std = quantile_noise / np.maximum(stds, quantile_noise)
            quantile_train += noise_std * np.random.randn(*quantile_train.shape)

            quantile_train = pd.DataFrame(quantile_train, columns=X_train.columns, index=X_train.index)

            self.normalizer = sklearn.preprocessing.QuantileTransformer(
                n_quantiles=min(quantile_train.shape[0], 1000),
                output_distribution='normal',
            )

            self.normalizer.fit(quantile_train.values.astype(np.float64))
            X_train_processed = self.normalizer.transform(X_train.values.astype(np.float64))
            X_val_processed = self.normalizer.transform(X_val.values.astype(np.float64)) if X_val is not None else None

            self.mean = np.mean(y_train)
            self.std = np.std(y_train)

            self.number_of_variables = X_train_processed.shape[1]
            if self.objective == 'classification' or self.objective == 'binary':
                self.number_of_classes = len(np.unique(y_train))
                self.class_weights = sklearn.utils.class_weight.compute_class_weight(
                    class_weight='balanced', classes=np.unique(y_train), y=y_train
                )
                self.class_weight_dict = {}
                for i in range(self.number_of_classes):
                    self.class_weight_dict[i] = self.class_weights[i]
            else:
                self.number_of_classes = 1
                self.class_weights = np.ones_like(np.unique(y_train))
                self.class_weight_dict = None

        # Common model building logic
        self.build_model()

        self.compile(loss=self.loss_name, metrics=self.metrics_name, mean=self.mean, std=self.std,
                     class_weight=self.class_weights)

        # Create training dataset
        train_data = tf.data.Dataset.from_tensor_slices(
            (tf.dtypes.cast(tf.convert_to_tensor(X_train_processed), tf.float32),
             tf.dtypes.cast(tf.convert_to_tensor(y_train), tf.float32)))

        train_data = (train_data
                      .shuffle(32_768)
                      .cache()
                      .batch(batch_size=self.batch_size, drop_remainder=False)
                      .prefetch(tf.data.AUTOTUNE)
                      )

        # Enhanced validation data handling with Bootstrap-then-Refine awareness
        validation_data = None  # Initialize to ensure it's always defined

        if bootstrap_refine_mode:
            # Bootstrap-then-Refine mode: online learning without separate validation
            #print("   🔄 Online learning mode: No separate validation data needed")
            monitor = 'loss'  # Monitor training loss only

            # Skip validation data creation for online learning
            # Each mini-batch has its own immediate test evaluation in the outer loop

        else:
            # Standard GradTree mode: use provided validation data if available
            if X_val_processed is not None and y_val is not None:
                validation_data = tf.data.Dataset.from_tensor_slices(
                    (tf.dtypes.cast(tf.convert_to_tensor(X_val_processed), tf.float32),
                     tf.dtypes.cast(tf.convert_to_tensor(y_val), tf.float32)))

                validation_data = (validation_data
                                   .cache()
                                   .batch(batch_size=self.batch_size, drop_remainder=False)
                                   .prefetch(tf.data.AUTOTUNE)
                                   )
                monitor = 'val_loss'
            else:
                monitor = 'loss'

        # Callback configuration with mode-specific settings
        if 'callbacks' not in kwargs.keys():
            callbacks = []

        # Early stopping logic with Bootstrap-then-Refine awareness
        if bootstrap_refine_mode:
            # For online learning, use minimal patience and more lenient stopping
            if validation_data is not None:  # Only if validation data exists
                early_stopping = tf.keras.callbacks.EarlyStopping(
                    monitor=monitor,
                    patience=max(1, self.early_stopping_epochs // 3),  # Reduced patience for online learning
                    min_delta=1e-2,  # More lenient delta for mini-batch learning
                    restore_best_weights=True
                )
                callbacks.append(early_stopping)
            # If no validation data, skip early stopping for online learning

        else:
            # Standard mode: use full early stopping configuration
            early_stopping = tf.keras.callbacks.EarlyStopping(
                monitor=monitor,
                patience=self.early_stopping_epochs,
                min_delta=1e-3,
                restore_best_weights=True
            )
            callbacks.append(early_stopping)

        # Add learning rate reduction if requested
        if 'reduce_lr' in kwargs.keys() and kwargs['reduce_lr']:
            reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
                factor=0.2,
                patience=self.early_stopping_epochs // 3
            )
            callbacks.append(reduce_lr)

        # Execute training with proper configuration
        super(GradTree, self).fit(
            train_data,
            validation_data=validation_data,  # Now always properly defined (None or valid dataset)
            epochs=kwargs.get('epochs', self.epochs),
            callbacks=callbacks,
            class_weight=self.class_weight_dict,
            verbose=kwargs.get('verbose', self.verbose),
            **{k: v for k, v in kwargs.items() if k not in ['epochs', 'verbose', 'callbacks', 'reduce_lr']}
        )

    def build_model(self):
        # 🔧 PROTECTION: 防止重复构建已经自定义初始化的模型
        if (hasattr(self, 'use_custom_init') and self.use_custom_init and
                hasattr(self, 'output_layer') and self.output_layer is not None):
            #print("🔍 [DEBUG] build_model skipped - protecting custom initialized model")
            return
        #print(f"🔍 [DEBUG] build_model() proceeding with model construction")
        #print(f"🔍 [DEBUG] build_model() called! Creating new GradTreeBlock instance")
        #print(f"🔍 [DEBUG] Current GradTreeBlock id: {id(getattr(self, 'output_layer', None))}")

        self.config['mean'] = self.mean
        self.config['std'] = self.std
        self.config['number_of_classes'] = self.number_of_classes
        self.config['number_of_variables'] = self.number_of_variables

        # 新增：传递custom initialization信息给GradTreeBlock
        if self.use_custom_init:
            self.config['custom_initialization'] = self.custom_initialization
            #print("🎯 GradTree: Passing custom matrices to GradTreeBlock")

        self.output_layer = GradTreeBlock(**self.config)
        #print(f"🔍 [DEBUG] New GradTreeBlock id: {id(self.output_layer)}")
        self.output_layer.build((None, self.number_of_variables))

    def compile(self,
                loss,
                metrics,
                **kwargs):

        if self.objective == 'classification':

            if loss == 'crossentropy':
                if not self.focal_loss:
                    loss_function = tf.keras.losses.SparseCategoricalCrossentropy(
                        from_logits=self.from_logits)  # tf.keras.losses.get('categorical_crossentropy')
                else:
                    loss_function = SparseCategoricalFocalLoss(gamma=2, class_weight=self.class_weights,
                                                               from_logits=self.from_logits)
            else:
                loss_function = tf.keras.losses.get(loss)
                try:
                    loss_function.from_logits = self.from_logits
                except:
                    pass
        elif self.objective == 'binary':
            if loss == 'crossentropy':
                if not self.focal_loss:
                    loss_function = tf.keras.losses.BinaryCrossentropy(
                        from_logits=self.from_logits)  # tf.keras.losses.get('binary_crossentropy')
                else:
                    loss_function = tf.keras.losses.BinaryFocalCrossentropy(alpha=0.5, gamma=2,
                                                                            apply_class_balancing=self.apply_class_balancing,
                                                                            from_logits=self.from_logits)
            else:
                loss_function = tf.keras.losses.get(loss)
                try:
                    loss_function.from_logits = self.from_logits
                except:
                    pass

        elif self.objective == 'regression':
            loss_function = loss_function_regression(loss_name=loss, mean=kwargs['mean'], std=kwargs['std'])

        loss_function = loss_function_weighting(loss_function, temp=self.temperature)
        self.index_optimizer = get_optimizer_by_name(optimizer_name=self.optimizer_name,
                                                     learning_rate=self.learning_rate_index, warmup_steps=0,
                                                     cosine_decay_steps=self.cosine_decay_steps)
        self.values_optimizer = get_optimizer_by_name(optimizer_name=self.optimizer_name,
                                                      learning_rate=self.learning_rate_values, warmup_steps=0,
                                                      cosine_decay_steps=self.cosine_decay_steps)
        self.leaf_optimizer = get_optimizer_by_name(optimizer_name=self.optimizer_name,
                                                    learning_rate=self.learning_rate_leaf, warmup_steps=0,
                                                    cosine_decay_steps=self.cosine_decay_steps)

        if metrics is None:
            metrics = []
        elif isinstance(metrics, list):
            metrics_new = []
            for name in metrics:
                if name == 'F1':
                    metrics.append(F1ScoreSparse(average='macro', num_classes=self.number_of_classes, threshold=0.5))
                elif name == 'Accuracy':
                    metrics.append(AccuracySparse(average='macro', num_classes=self.number_of_classes, threshold=0.5))
                elif name == 'R2':
                    metrics.append(R2ScoreTransform(mean=kwargs['mean'], std=kwargs['std']))
            metrics = metrics_new
        else:
            if metrics == 'F1':
                metrics = [F1ScoreSparse(average='macro', num_classes=self.number_of_classes, threshold=0.5)]
            elif metrics == 'Accuracy':
                metrics = [AccuracySparse(average='macro', num_classes=self.number_of_classes, threshold=0.5)]
            elif metrics == 'R2':
                metrics = [R2ScoreTransform(mean=kwargs['mean'], std=kwargs['std'])]

        super(GradTree, self).compile(loss=loss_function, metrics=metrics)

    def train_step(self, data):

        if len(data) == 3:
            x, y, sample_weight = data
        else:
            x, y = data
            sample_weight = None

        if not self.built:
            self(x)

        with tf.GradientTape() as index_tape:
            with tf.GradientTape() as values_tape:
                with tf.GradientTape() as leaf_tape:
                    index_tape.watch(self.output_layer.split_index_array)
                    values_tape.watch(self.output_layer.split_values)
                    leaf_tape.watch(self.output_layer.leaf_classes_array)

                    y_pred = self(x, training=True)

                    # Compute the loss
                    loss = self.compiled_loss(y, y_pred, sample_weight=sample_weight, regularization_losses=self.losses)

        # 应用activation mask到梯度更新（新增部分）
        if self.split_index_trainable:
            index_gradients = index_tape.gradient(loss, [self.output_layer.split_index_array])
            if self.use_custom_init and hasattr(self.output_layer, 'activation_mask'):
                index_gradients = self._apply_gradient_masking(index_gradients, 'index')
            self.index_optimizer.apply_gradients(zip(index_gradients, [self.output_layer.split_index_array]))

        if self.split_values_trainable:
            values_gradients = values_tape.gradient(loss, [self.output_layer.split_values])
            if self.use_custom_init and hasattr(self.output_layer, 'activation_mask'):
                values_gradients = self._apply_gradient_masking(values_gradients, 'values')
            self.values_optimizer.apply_gradients(zip(values_gradients, [self.output_layer.split_values]))

        if self.leaf_trainable:
            leaf_gradients = leaf_tape.gradient(loss, [self.output_layer.leaf_classes_array])
            # Leaf gradients don't need masking as they correspond to physical leaves
            self.leaf_optimizer.apply_gradients(zip(leaf_gradients, [self.output_layer.leaf_classes_array]))

            # Update metrics (optional)
        self.compiled_metrics.update_state(y, y_pred)

        # Return a dict mapping metric names to current values
        return {m.name: m.result() for m in self.metrics}

    def _apply_gradient_masking(self, gradients, gradient_type):
        """
        Apply activation mask to gradients, ensuring only active nodes receive updates.

        This prevents Stage 2 optimization from corrupting the structural knowledge
        learned in Stage 1 by restricting gradient flow to only the nodes that
        were actually present in the original DFDT tree.

        Args:
            gradients: List of gradient tensors
            gradient_type: 'index' or 'values' to determine masking strategy

        Returns:
            Masked gradients respecting activation constraints
        """
        if not gradients or gradients[0] is None:
            return gradients

        activation_mask = self.output_layer.activation_mask  # Shape: [estimators, internal_nodes]

        masked_gradients = []
        for grad in gradients:
            if grad is not None:
                # Expand mask to match gradient dimensions
                # grad shape: [estimators, internal_nodes, features]
                # mask shape: [estimators, internal_nodes] -> [estimators, internal_nodes, 1]
                mask_expanded = tf.expand_dims(activation_mask, axis=-1)
                mask_broadcasted = tf.broadcast_to(mask_expanded, tf.shape(grad))

                # Apply mask to gradients
                masked_grad = grad * mask_broadcasted
                masked_gradients.append(masked_grad)
            else:
                masked_gradients.append(grad)

        return masked_gradients

    def predict(self, X, batch_size=64, verbose=0):
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)

        # Bootstrap-then-Refine mode: skip preprocessing (data already processed)
        if hasattr(self, 'custom_initialization') and self.custom_initialization is not None:
            #print("🔧 GradTree: Bootstrap-then-Refine prediction mode - using preprocessed data directly")
            X_processed = X.values.astype(np.float64)

        else:
            # Standard GradTree mode: apply full preprocessing pipeline
            X = self.encoder_loo.transform(X)
            X = self.encoder_ohe.transform(X)
            X = X.fillna(self.median_train)
            X_processed = self.normalizer.transform(X.values.astype(np.float64))

        # Common prediction logic for both modes
        preds = super(GradTree, self).predict(X_processed, batch_size, verbose=verbose)
        preds = tf.convert_to_tensor(preds)

        if self.objective == 'regression':
            preds = preds * self.std + self.mean
        else:
            if self.from_logits:
                if self.objective == 'binary':
                    preds = tf.math.sigmoid(preds)
                elif self.objective == 'classification':
                    preds = tf.keras.activations.softmax(preds)

        if self.objective == 'binary':
            preds = tf.stack([1 - tf.squeeze(preds), tf.squeeze(preds)], axis=-1)

        return preds.numpy()

    def set_params(self, **kwargs):

        if self.config is None:
            self.config = {
                'objective': 'binary',

                'depth': 6,
                'n_estimators': 1,

                'learning_rate_index': 0.01,
                'learning_rate_values': 0.01,
                'learning_rate_leaf': 0.01,
                'temperature': 0.0,

                'optimizer': 'SWA',
                'cosine_decay_steps': 0,

                'initializer': 'RandomNormal',

                'from_logits': True,
                'apply_class_balancing': True,

                'metrics': ['F1'],  # F1, Accuracy, R2
                'random_seed': 42,
                'verbose': 0,

                'epochs': 1,# ✅ 添加这一行
            }

        self.config.update(kwargs)

        if 'loss' not in self.config.keys():
            if self.config['objective'] == 'classification' or self.config['objective'] == 'binary':
                self.config['loss'] = 'crossentropy'
                self.config['focal_loss'] = False
            elif self.config['objective'] == 'regression':
                self.config['loss'] = 'mse'
                self.config['focal_loss'] = False

        self.config['optimizer_name'] = self.config.pop('optimizer')
        self.config['loss_name'] = self.config.pop('loss')
        if 'metrics' in self.config.keys():
            self.config['metrics_name'] = self.config.pop('metrics')
        else:
            self.config['metrics_name'] = []
        for arg_key, arg_value in self.config.items():
            setattr(self, arg_key, arg_value)

        self.leaf_trainable = True
        self.split_index_trainable = True
        self.split_values_trainable = True
        self.weights_trainable = True

        tf.keras.utils.set_random_seed(self.random_seed)

    def get_params(self):
        return self.config

    @classmethod
    def define_trial_parameters(cls, trial, args):
        params = {
            'depth': trial.suggest_int("depth", 3, 10),

            'learning_rate_index': trial.suggest_float("learning_rate_index", 0.0001, 0.25),
            'learning_rate_values': trial.suggest_float("learning_rate_values", 0.0001, 0.25),
            'learning_rate_leaf': trial.suggest_float("learning_rate_leaf", 0.0001, 0.25),

            'cosine_decay_steps': trial.suggest_categorical("cosine_decay_steps", [0, 100, 1000]),
        }

        try:
            if args['objective'] != 'regression':
                params['focal_loss'] = trial.suggest_categorical("focal_loss", [True, False])
                params['temperature'] = trial.suggest_categorical("temperature", [0, 0.25])
        except:
            if self.objective != 'regression':
                params['focal_loss'] = trial.suggest_categorical("focal_loss", [True, False])
                params['temperature'] = trial.suggest_categorical("temperature", [0, 0.25])
        return params

    @classmethod
    def get_random_parameters(cls, seed):
        rs = np.random.RandomState(seed)
        params = {
            'depth': rs.randint(3, 10),

            'learning_rate_index': rs.uniform(0.0001, 0.25),
            'learning_rate_values': rs.uniform(0.0001, 0.25),
            'learning_rate_leaf': rs.uniform(0.0001, 0.25),

            'cosine_decay_steps': rs.choice([0, 100, 1000], p=[0.5, 0.25, 0.25]),
        }

        if self.objective != 'regression':
            params['focal_loss'] = rs.choice([True, False])
            params['temperature'] = rs.choice([1, 1 / 3, 1 / 5, 1 / 7, 1 / 9, 0], p=[0.1, 0.1, 0.1, 0.1, 0.1, 0.5]),

        return params

    @classmethod
    def default_parameters(cls):
        params = {
            'depth': 6,
            'n_estimators': 1,

            'learning_rate_index': 0.01,
            'learning_rate_values': 0.01,
            'learning_rate_leaf': 0.01,

            'optimizer': 'SWA',
            'cosine_decay_steps': 0,
            'temperature': 0.0,

            'initializer': 'RandomNormal',

            'loss': 'crossentropy',
            'focal_loss': False,

            'from_logits': True,
            'apply_class_balancing': True,
        }

        return params


class GradTreeBlock(tf.keras.layers.Layer):
    def __init__(self,
                 name='GradTreeBlock',
                 trainable=True,
                 dtype='float',
                 custom_initialization=None,  # 新增参数
                 **kwargs):
        super(GradTreeBlock, self).__init__()

        for arg_key, arg_value in kwargs.items():
            setattr(self, arg_key, arg_value)

        # 新增：保存custom initialization信息
        self.custom_initialization = custom_initialization
        self.use_custom_init = custom_initialization is not None

        self.internal_node_num_ = 2 ** self.depth - 1
        self.leaf_node_num_ = 2 ** self.depth

        tf.keras.utils.set_random_seed(self.random_seed)

    def build(self, input_shape):

        # 🔍 调试：记录每次build调用
        #print(f"🔍 [DEBUG] build() called at step, input_shape: {input_shape}")
        #print(
        #    f"🔍 [DEBUG] Current _custom_variables_registered: {getattr(self, '_custom_variables_registered', 'Not Set')}")

        # 检查变量是否真实存在
        # if hasattr(self, 'split_values'):
        #     try:
        #         shape_check = self.split_values.shape
        #         print(f"🔍 [DEBUG] split_values exists and accessible: {shape_check}")
        #     except Exception as e:
        #         print(f"🔍 [DEBUG] split_values exists but NOT accessible: {e}")
        # else:
        #     print(f"🔍 [DEBUG] split_values does not exist")
        #
        # print("🔍 [DEBUG] ---- build() execution continues ----")

        if self.built:
            return

        tf.keras.utils.set_random_seed(self.random_seed)

        self.data_shape = self.number_of_variables
        self.number_of_variables = input_shape[-1]
        self.selected_variables = self.number_of_variables

        self.path_identifier_list = []
        self.internal_node_index_list = []
        for leaf_index in tf.unstack(tf.constant([i for i in range(self.leaf_node_num_)])):
            for current_depth in tf.unstack(tf.constant([i for i in range(1, self.depth + 1)])):
                path_identifier = tf.cast(
                    tf.math.floormod(tf.math.floor(leaf_index / (tf.math.pow(2, (self.depth - current_depth)))), 2),
                    tf.float32)
                internal_node_index = tf.cast(tf.cast(tf.math.pow(2, (current_depth - 1)), tf.float32) + tf.cast(
                    tf.math.floor(leaf_index / (tf.math.pow(2, (self.depth - (current_depth - 1))))), tf.float32) - 1.0,
                                              tf.int64)
                self.path_identifier_list.append(path_identifier)
                self.internal_node_index_list.append(internal_node_index)
        self.path_identifier_list = tf.reshape(tf.stack(self.path_identifier_list), (-1, self.depth))
        self.internal_node_index_list = tf.reshape(tf.cast(tf.stack(self.internal_node_index_list), tf.int64),
                                                   (-1, self.depth))

        leaf_classes_array_shape = [self.n_estimators,
                                    self.leaf_node_num_, ] if self.objective == 'binary' or self.objective == 'regression' else [
            self.n_estimators, self.leaf_node_num_, self.number_of_classes]

        # 关键修改：根据是否有custom initialization决定初始化方式
        if self.use_custom_init:
            self._initialize_with_custom_matrices(leaf_classes_array_shape)
        else:
            self._initialize_with_random_matrices(leaf_classes_array_shape)

    def _initialize_with_custom_matrices(self, leaf_classes_array_shape):
        """
        Initialize GradTreeBlock using custom matrices from Tree-to-Parameters extractor.

        Enhanced version with TensorFlow graph compilation compatibility.
        This method replaces the original random initialization with intelligent values
        derived from Stage 1's structure learning phase.
        """
        # if hasattr(self, '_custom_variables_registered') and self._custom_variables_registered:
        #     print("🔍 [DEBUG] Checking if variables are truly accessible...")
        #
        #     # 逐个检查关键变量
        #     variables_ok = True
        #     for var_name in ['split_values', 'split_index_array', 'leaf_classes_array']:
        #         if hasattr(self, var_name):
        #             try:
        #                 var = getattr(self, var_name)
        #                 _ = var.shape  # 尝试访问
        #                 print(f"🔍 [DEBUG] {var_name}: ✅ OK")
        #             except Exception as e:
        #                 print(f"🔍 [DEBUG] {var_name}: ❌ FAILED - {e}")
        #                 variables_ok = False
        #         else:
        #             print(f"🔍 [DEBUG] {var_name}: ❌ MISSING")
        #             variables_ok = False
        #
        #     if variables_ok:
        #         print("⚠️ Skipping re-initialization (variables confirmed accessible)")
        #         return
        #     else:
        #         print("🚨 Variables marked as registered but actually inaccessible! Re-initializing...")
        #         # 继续执行下面的初始化代码
        matrices = self.custom_initialization

        print("🔧 GradTreeBlock: Initializing with custom matrices from Stage 1")

        # Use add_weight to register variables properly with TensorFlow
        self.split_values = self.add_weight(
            name="split_values",
            shape=matrices['T'].shape,
            initializer=tf.constant_initializer(matrices['T'].astype(np.float32)),
            trainable=True
        )

        self.split_index_array = self.add_weight(
            name="split_index_array",
            shape=matrices['I'].shape,
            initializer=tf.constant_initializer(matrices['I'].astype(np.float32)),
            trainable=True
        )

        self.leaf_classes_array = self.add_weight(
            name="leaf_classes_array",
            shape=matrices['L'].shape,
            initializer=tf.constant_initializer(matrices['L'].astype(np.float32)),
            trainable=True
        )

        # Constant mask for node activation
        self.activation_mask = tf.constant(matrices['M'].astype(np.float32), name="activation_mask")

        # 🔒 Mark as initialized
        self._custom_variables_registered = True

        print(f"✅ Custom initialization complete with graph-compatible variables")
        print(f"   Active nodes: {int(tf.reduce_sum(self.activation_mask))}/{self.internal_node_num_}")

    def _initialize_with_random_matrices(self, leaf_classes_array_shape):
        """
        Initialize GradTreeBlock using original random initialization.

        This preserves the exact original behavior for backward compatibility.
        """
        # 保持原有的初始化代码完全不变
        self.split_values = self.add_weight(name="split_values",
                                            initializer=tf.keras.initializers.get({'class_name': self.initializer,
                                                                                   'config': {
                                                                                       'seed': self.random_seed + 2}}),
                                            trainable=True,
                                            shape=[self.n_estimators, self.internal_node_num_, self.selected_variables])

        self.split_index_array = self.add_weight(name="split_index_array",
                                                 initializer=tf.keras.initializers.get({'class_name': self.initializer,
                                                                                        'config': {
                                                                                            'seed': self.random_seed + 3}}),
                                                 trainable=True,
                                                 shape=[self.n_estimators, self.internal_node_num_,
                                                        self.selected_variables])

        self.leaf_classes_array = self.add_weight(name="leaf_classes_array",
                                                  initializer=tf.keras.initializers.get({'class_name': self.initializer,
                                                                                         'config': {
                                                                                             'seed': self.random_seed + 4}}),
                                                  trainable=True,
                                                  shape=leaf_classes_array_shape)

    def call(self, inputs, training, output_weights=False):

        # einsum syntax: e - number of estimators; b - batch size; d - depth, n - number of features, i - internal node num by estimator, l - leaf node num by estimator, c - number of classes
        X_estimator = tf.expand_dims(inputs, 1)

        # entmax transformaton
        split_index_array = entmax15(self.split_index_array)

        # use ST-Operator to get one-hot encoded vector for feature index
        adjust_constant = tf.stop_gradient(split_index_array - tfa.seq2seq.hardmax(split_index_array))
        split_index_array = split_index_array - adjust_constant

        # generate tensor for further calculation:
        # - internal_node_index_list holds the indices for the internal nodes traversed for each path (there are l paths) in the tree
        # - for each estimator and for each path in each estimator, the tensors hold the information for all internal nodex traversed
        # - the resulting shape of the tensors is (e, l, d, n):
        #       - e is the number of estimators
        #       - l the number of leaf nodes  (i.e. the number of paths)
        #       - d is the depth (i.e. the length of each path)
        #       - n is the number of variables (one value is stored for each variable)
        split_index_array_selected = tf.gather(split_index_array, self.internal_node_index_list, axis=1)
        split_values_selected = tf.gather(self.split_values, self.internal_node_index_list, axis=1)

        # as split_index_array_selected is one-hot-encoded, taking the sum over the last axis after multiplication results in selecting the desired value at the index
        s1_sum = tf.einsum("eldn,eldn->eld", split_values_selected, split_index_array_selected)
        s2_sum = tf.einsum("ben,eldn->beld", X_estimator, split_index_array_selected)

        # calculate the split (output shape: (b, e, l, d))
        node_result = (tf.nn.softsign(s1_sum - s2_sum) + 1) / 2
        # use round operation with ST operator to get hard decision for each node
        node_result_corrected = node_result - tf.stop_gradient(node_result - tf.round(node_result))

        # 新增：应用activation mask控制
        if self.use_custom_init and hasattr(self, 'activation_mask'):
            node_result_corrected = self._apply_activation_mask_control(node_result_corrected)

        # reduce the path via multiplication to get result for each path (in each estimator) based on the results of the corresponding internal nodes (output shape: (b, e, l))
        p = tf.reduce_prod(((1 - self.path_identifier_list) * node_result_corrected + self.path_identifier_list * (
                    1 - node_result_corrected)), axis=3)

        # get raw prediction for each estimator
        # optionally transform to probability distribution before weighting
        if self.objective == 'regression':
            layer_output = tf.einsum('el,bel->be', self.leaf_classes_array, p)
        elif self.objective == 'binary':
            if self.from_logits:
                layer_output = tf.einsum('el,bel->be', self.leaf_classes_array, p)
            else:
                layer_output = tf.math.sigmoid(tf.einsum('el,bel->be', self.leaf_classes_array, p))
        elif self.objective == 'classification':
            if self.from_logits:
                layer_output = tf.einsum('elc,bel->bec', self.leaf_classes_array, p)
            else:
                layer_output = tf.keras.activations.softmax(tf.einsum('elc,bel->bec', self.leaf_classes_array, p))

        return layer_output

    # 在 GradTree_OriginalCode.py 的 GradTreeBlock 类中新增方法
    def _apply_activation_mask_control(self, node_result_corrected):
        """
        Apply activation mask to control which nodes participate in decision making.

        This is the core mechanism that preserves Stage 1 structure knowledge during
        Stage 2 optimization. Inactive nodes use default routing (always go left),
        while active nodes use their learned decision logic.

        Args:
            node_result_corrected: Original node decisions [batch, estimators, leaves, depth]

        Returns:
            Masked node decisions respecting Stage 1 structure
        """
        # Get batch size and other dimensions
        batch_size = tf.shape(node_result_corrected)[0]

        # Gather activation status for each node in each path
        # self.internal_node_index_list shape: [leaves, depth]
        # self.activation_mask shape: [estimators, internal_nodes]
        node_mask_for_path = tf.gather(
            self.activation_mask,
            self.internal_node_index_list,
            axis=1
        )  # Shape: [estimators, leaves, depth]

        # Expand to include batch dimension
        node_mask_expanded = tf.expand_dims(node_mask_for_path, axis=0)  # [1, estimators, leaves, depth]
        node_mask_expanded = tf.broadcast_to(
            node_mask_expanded,
            tf.shape(node_result_corrected)
        )  # [batch, estimators, leaves, depth]

        # For inactive nodes, use default decision (go left = 1.0)
        # This implements the "consistent left traversal" strategy from our logical-to-physical mapping
        default_decision = tf.ones_like(node_result_corrected)

        # Apply mask: active nodes use computed decision, inactive nodes use default
        masked_node_result = (node_result_corrected * node_mask_expanded +
                              default_decision * (1.0 - node_mask_expanded))

        return masked_node_result

    @classmethod
    def from_config(cls, config):
        return cls(**config)


def entmax15(inputs, axis=-1):
    # Implementation taken from: https://github.com/deep-spin/entmax/tree/master/entmax

    """
    Entmax 1.5 implementation, heavily inspired by
     * paper: https://arxiv.org/pdf/1905.05702.pdf
     * pytorch code: https://github.com/deep-spin/entmax
    :param inputs: similar to softmax logits, but for entmax1.5
    :param axis: entmax1.5 outputs will sum to 1 over this axis
    :return: entmax activations of same shape as inputs
    """

    @tf.custom_gradient
    def _entmax_inner(inputs):
        with tf.name_scope('entmax'):
            inputs = inputs / 2  # divide by 2 so as to solve actual entmax
            inputs -= tf.reduce_max(inputs, axis, keepdims=True)  # subtract max for stability

            threshold, _ = entmax_threshold_and_support(inputs, axis)
            outputs_sqrt = tf.nn.relu(inputs - threshold)
            outputs = tf.square(outputs_sqrt)

        def grad_fn(d_outputs):
            with tf.name_scope('entmax_grad'):
                d_inputs = d_outputs * outputs_sqrt
                q = tf.reduce_sum(d_inputs, axis=axis, keepdims=True)
                q = q / tf.reduce_sum(outputs_sqrt, axis=axis, keepdims=True)
                d_inputs -= q * outputs_sqrt
                return d_inputs

        return outputs, grad_fn

    return _entmax_inner(inputs)


def top_k_over_axis(inputs, k, axis=-1, **kwargs):
    """ performs tf.nn.top_k over any chosen axis """
    with tf.name_scope('top_k_along_axis'):
        if axis == -1:
            return tf.nn.top_k(inputs, k, **kwargs)

        perm_order = list(range(inputs.shape.ndims))
        perm_order.append(perm_order.pop(axis))
        inv_order = [perm_order.index(i) for i in range(len(perm_order))]

        input_perm = tf.transpose(inputs, perm_order)
        input_perm_sorted, sort_indices_perm = tf.nn.top_k(
            input_perm, k=k, **kwargs)

        input_sorted = tf.transpose(input_perm_sorted, inv_order)
        sort_indices = tf.transpose(sort_indices_perm, inv_order)
    return input_sorted, sort_indices


def _make_ix_like(inputs, axis=-1):
    """ creates indices 0, ... , input[axis] unsqueezed to input dimensios """
    assert inputs.shape.ndims is not None
    rho = tf.cast(tf.range(1, tf.shape(inputs)[axis] + 1), dtype=inputs.dtype)
    view = [1] * inputs.shape.ndims
    view[axis] = -1
    return tf.reshape(rho, view)


def gather_over_axis(values, indices, gather_axis):
    """
    replicates the behavior of torch.gather for tf<=1.8;
    for newer versions use tf.gather with batch_dims
    :param values: tensor [d0, ..., dn]
    :param indices: int64 tensor of same shape as values except for gather_axis
    :param gather_axis: performs gather along this axis
    :returns: gathered values, same shape as values except for gather_axis
        If gather_axis == 2
        gathered_values[i, j, k, ...] = values[i, j, indices[i, j, k, ...], ...]
        see torch.gather for more detils
    """
    assert indices.shape.ndims is not None
    assert indices.shape.ndims == values.shape.ndims

    ndims = indices.shape.ndims
    gather_axis = gather_axis % ndims
    shape = tf.shape(indices)

    selectors = []
    for axis_i in range(ndims):
        if axis_i == gather_axis:
            selectors.append(indices)
        else:
            index_i = tf.range(tf.cast(shape[axis_i], dtype=indices.dtype), dtype=indices.dtype)
            index_i = tf.reshape(index_i, [-1 if i == axis_i else 1 for i in range(ndims)])
            index_i = tf.tile(index_i, [shape[i] if i != axis_i else 1 for i in range(ndims)])
            selectors.append(index_i)

    return tf.gather_nd(values, tf.stack(selectors, axis=-1))


def entmax_threshold_and_support(inputs, axis=-1):
    """
    Computes clipping threshold for entmax1.5 over specified axis
    NOTE this implementation uses the same heuristic as
    the original code: https://tinyurl.com/pytorch-entmax-line-203
    :param inputs: (entmax1.5 inputs - max) / 2
    :param axis: entmax1.5 outputs will sum to 1 over this axis
    """

    with tf.name_scope('entmax_threshold_and_support'):
        num_outcomes = tf.shape(inputs)[axis]
        inputs_sorted, _ = top_k_over_axis(inputs, k=num_outcomes, axis=axis, sorted=True)

        rho = _make_ix_like(inputs, axis=axis)

        mean = tf.cumsum(inputs_sorted, axis=axis) / rho

        mean_sq = tf.cumsum(tf.square(inputs_sorted), axis=axis) / rho
        delta = (1 - rho * (mean_sq - tf.square(mean))) / rho

        delta_nz = tf.nn.relu(delta)
        tau = mean - tf.sqrt(delta_nz)

        support_size = tf.reduce_sum(tf.cast(tf.less_equal(tau, inputs_sorted), tf.int64), axis=axis, keepdims=True)

        tau_star = gather_over_axis(tau, support_size - 1, axis)
    return tau_star, support_size


class R2ScoreTransform(tf.keras.metrics.Metric):
    def __init__(self, mean=0, std=1, name='r2score_transform', **kwargs):
        super().__init__(name=name, **kwargs)
        self.mean = mean
        self.std = std
        self.metric = tfa.metrics.RSquare()

    def update_state(self, y_true, y_pred, sample_weight=None):
        if not tf.keras.backend.learning_phase():
            y_true = (y_true - self.mean) / self.std

        # Update precision and recall
        self.metric.update_state(y_true, y_pred, sample_weight)

    def result(self):
        r2_score = self.metric.result()
        return r2_score

    def reset_states(self):
        self.metric.reset_states()


def loss_function_weighting(loss_function, temp=0.25):
    # Implementation of "Stochastic Re-weighted Gradient Descent via Distributionally Robust Optimization" from https://arxiv.org/abs/2306.09222

    loss_function.reduction = tf.keras.losses.Reduction.NONE

    def _loss_function_weighting(y_true, y_pred):
        loss = loss_function(y_true, y_pred)

        if temp > 0:
            clamped_loss = tf.clip_by_value(loss, clip_value_min=float('-inf'), clip_value_max=temp)

            out = loss * tf.stop_gradient(tf.exp(clamped_loss / (temp + 1)))
        else:
            out = loss

        return tf.reduce_mean(out)

    return _loss_function_weighting


def loss_function_regression(loss_name, mean, std):  # mean, log,
    loss_function = tf.keras.losses.get(loss_name)

    def _loss_function_regression(y_true, y_pred):
        # if tf.keras.backend.learning_phase():
        y_true = (y_true - mean) / std

        loss = loss_function(y_true, y_pred)

        return loss

    return _loss_function_regression


def _threshold_and_support(input, dim=-1):
    Xsrt = tf.sort(input, axis=dim, direction='DESCENDING')

    rho = tf.range(1, tf.shape(input)[dim] + 1, dtype=input.dtype)
    mean = tf.math.cumsum(Xsrt, axis=dim) / rho
    mean_sq = tf.math.cumsum(tf.square(Xsrt), axis=dim) / rho
    ss = rho * (mean_sq - tf.square(mean))
    delta = (1 - ss) / rho

    delta_nz = tf.maximum(delta, 0)
    tau = mean - tf.sqrt(delta_nz)

    support_size = tf.reduce_sum(tf.cast(tau <= Xsrt, tf.int32), axis=dim)
    tau_star = tf.gather(tau, support_size - 1, batch_dims=-1)
    return tau_star, support_size


def get_optimizer_by_name(optimizer_name, learning_rate, warmup_steps, cosine_decay_steps):
    if cosine_decay_steps > 0:
        learning_rate = tf.keras.optimizers.schedules.CosineDecayRestarts(
            initial_learning_rate=learning_rate,
            first_decay_steps=cosine_decay_steps,
            # first_decay_steps=steps_per_epoch,
        )

    if optimizer_name == 'SWA':
        optimizer = tfa.optimizers.SWA(optimizer=tf.keras.optimizers.legacy.Adam(learning_rate=learning_rate),
                                       average_period=5)
    elif optimizer_name == 'AdamW':
        optimizer = tf.keras.optimizers.AdamW()
    else:
        optimizer = tf.keras.optimizers.get(optimizer_name)
        optimizer.learning_rate = learning_rate

    return optimizer


class F1ScoreSparse(tf.keras.metrics.Metric):
    def __init__(self, num_classes, average='macro', threshold=0.5, name='f1score_sparse', **kwargs):
        super().__init__(name=name, **kwargs)
        self.num_classes = num_classes
        self.metric = tf.keras.metrics.F1Score(average=average, threshold=threshold)

    def update_state(self, y_true, y_pred, sample_weight=None):
        # Convert sparse labels to dense format
        if self.num_classes > 2:
            y_true_dense = tf.one_hot(tf.cast(tf.squeeze(y_true), tf.int32), depth=self.num_classes)
        else:
            y_true_dense = y_true
        # Update precision and recall
        self.metric.update_state(y_true_dense, y_pred, sample_weight)

    def result(self):
        f1_score = self.metric.result()
        return f1_score

    def reset_states(self):
        self.metric.reset_states()

    def get_config(self):
        config = super(F1ScoreSparse, self).get_config()
        config.update({
            'num_classes': self.num_classes,
            'metric': self.metric,
        })

        return config

    @classmethod
    def from_config(cls, config):
        return cls(**config)


class AccuracySparse(tf.keras.metrics.Metric):
    def __init__(self, num_classes, average='macro', threshold=0.5, name='accuracy_sparse', **kwargs):
        super().__init__(name=name, **kwargs)
        self.num_classes = num_classes
        self.metric = tf.keras.metrics.Accuracy(average=average, threshold=threshold)

    def update_state(self, y_true, y_pred, sample_weight=None):
        # Convert sparse labels to dense format
        if self.num_classes > 2:
            y_true_dense = tf.one_hot(tf.cast(tf.squeeze(y_true), tf.int32), depth=self.num_classes)
        else:
            y_true_dense = y_true
        # Update precision and recall
        self.metric.update_state(y_true_dense, y_pred, sample_weight)

    def result(self):
        f1_score = self.metric.result()
        return f1_score

    def reset_states(self):
        self.metric.reset_states()

    def get_config(self):
        config = super(AccuracySparse, self).get_config()
        config.update({
            'num_classes': self.num_classes,
            'metric': self.metric,
        })

        return config

    @classmethod
    def from_config(cls, config):
        return cls(**config)


# 在 GradTree.py 文件末尾新增
def create_gradtree_with_bootstrap_refine_init(extraction_result, **gradtree_params):
    """
    Convenience function to create GradTree with Bootstrap-then-Refine initialization.

    This function provides a clean interface for users of the Bootstrap-then-Refine
    framework, hiding the complexity of passing custom initialization through
    the GradTree constructor chain.

    Args:
        extraction_result: Result from TreeToParametersExtractor.extract_and_initialize()
        **gradtree_params: Standard GradTree parameters (objective, depth, etc.)

    Returns:
        Configured GradTree instance ready for Stage 2 training
    """
    # Extract matrices from our extraction result
    custom_matrices = extraction_result['matrices']

    # Set default parameters suitable for Bootstrap-then-Refine
    default_params = {
        'objective': 'binary',
        'depth': extraction_result['extraction_metadata']['final_depth'],
        'n_estimators': 1,
        'learning_rate_index': 0.01,
        'learning_rate_values': 0.01,
        'learning_rate_leaf': 0.01,
        'optimizer': 'SWA',
        'from_logits': True
    }

    # Merge with user-provided parameters
    final_params = {**default_params, **gradtree_params}

    print(f"🚀 Creating GradTree with Bootstrap-then-Refine initialization")
    print(
        f"   Depth: {final_params['depth']}, Strategy: {extraction_result['extraction_metadata']['initialization_strategy']}")

    # Create GradTree with custom initialization
    gradtree = GradTree(final_params, {}, custom_initialization=custom_matrices)

    return gradtree



