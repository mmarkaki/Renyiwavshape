#!/usr/bin/env python3
"""
Test script for Rényi MINE integration with WavShape

This script tests the integration of Rényi MINE estimators with WavShape
to ensure everything works correctly.

Usage:
    python test_renyi_integration.py
"""

import logging
import torch
import numpy as np
from pathlib import Path

# Import Rényi MINE estimators
from mi_estimators_new import R_MINE_VAR_v1, R_MINE_VAR_v2, R_MINE_VAR_v2

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def test_renyi_mine_creation():
    """Test that Rényi MINE models can be created successfully."""
    logger.info("Testing Rényi MINE model creation...")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_dim, y_dim = 128, 1
    hidden_size = 64
    hidden_size_ext = 32
    beta_values = [0.1, 0.5, 1.0]
    var_flag = True
    
    try:
        # Test R_MINE_VAR_v1
        model_v1 = R_MINE_VAR_v1(
            x_dim=x_dim,
            y_dim=y_dim,
            hidden_size=hidden_size,
            hidden_size_ext=hidden_size_ext,
            beta_values=beta_values,
            var_flag=var_flag
        ).to(device)
        logger.info("✓ R_MINE_VAR_v1 created successfully")
        
        # Test R_MINE_VAR_v2
        model_v2 = R_MINE_VAR_v2(
            x_dim=x_dim,
            y_dim=y_dim,
            hidden_size=hidden_size,
            hidden_size_ext=hidden_size_ext,
            beta_values=beta_values,
            var_flag=var_flag
        ).to(device)
        logger.info("✓ R_MINE_VAR_v2 created successfully")
        
        # Test R_MINE_VAR_v2
        model_v3 = R_MINE_VAR_v2(
            x_dim=x_dim,
            y_dim=y_dim,
            hidden_size=hidden_size,
            hidden_size_ext=hidden_size_ext,
            beta_values=beta_values,
            var_flag=var_flag
        ).to(device)
        logger.info("✓ R_MINE_VAR_v2 created successfully")
        
        return True
        
    except Exception as e:
        logger.error(f"✗ Failed to create Rényi MINE models: {e}")
        return False


def test_renyi_mine_forward():
    """Test forward pass of Rényi MINE models."""
    logger.info("Testing Rényi MINE forward pass...")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_dim, y_dim = 128, 1
    hidden_size = 64
    hidden_size_ext = 32
    beta_values = [0.1, 0.5, 1.0]
    var_flag = True
    batch_size = 32
    
    # Create test data
    x_samples = torch.randn(batch_size, x_dim).to(device)
    y_samples = torch.randn(batch_size, y_dim).to(device)
    
    # Create joint and marginal samples
    joint_samples = torch.cat([x_samples, y_samples], dim=-1)
    
    # Create marginal samples by shuffling
    random_index = torch.randint(batch_size, (batch_size,)).long().to(device)
    y_shuffle = y_samples[random_index]
    marginal_samples = torch.cat([x_samples, y_shuffle], dim=-1)
    
    try:
        # Test R_MINE_VAR_v1
        model_v1 = R_MINE_VAR_v1(
            x_dim=x_dim, y_dim=y_dim, hidden_size=hidden_size,
            hidden_size_ext=hidden_size_ext, beta_values=beta_values, var_flag=var_flag
        ).to(device)
        
        # Use the mi_est method which handles the network forward pass internally
        mi_estimate_v1, loss_v1 = model_v1.mi_est(x_samples, y_samples, lambda_VR=0.1)
        logger.info(f"✓ R_MINE_VAR_v1: MI = {mi_estimate_v1:.6f}, Loss = {loss_v1:.6f}")
        
        # Test R_MINE_VAR_v2
        model_v2 = R_MINE_VAR_v2(
            x_dim=x_dim, y_dim=y_dim, hidden_size=hidden_size,
            hidden_size_ext=hidden_size_ext, beta_values=beta_values, var_flag=var_flag
        ).to(device)
        
        mi_estimate_v2, loss_v2 = model_v2.mi_est(x_samples, y_samples, lambda_VR=0.1)
        logger.info(f"✓ R_MINE_VAR_v2: MI = {mi_estimate_v2:.6f}, Loss = {loss_v2:.6f}")
        
        # Test R_MINE_VAR_v2
        model_v3 = R_MINE_VAR_v2(
            x_dim=x_dim, y_dim=y_dim, hidden_size=hidden_size,
            hidden_size_ext=hidden_size_ext, beta_values=beta_values, var_flag=var_flag
        ).to(device)
        
        mi_estimate_v3, loss_v3 = model_v3.mi_est(x_samples, y_samples, lambda_VR=0.1)
        logger.info(f"✓ R_MINE_VAR_v2: MI = {mi_estimate_v3:.6f}, Loss = {loss_v3:.6f}")
        
        return True
        
    except Exception as e:
        logger.error(f"✗ Failed to run forward pass: {e}")
        return False


def test_renyi_mine_training():
    """Test training of Rényi MINE models."""
    logger.info("Testing Rényi MINE training...")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_dim, y_dim = 128, 1
    hidden_size = 64
    hidden_size_ext = 32
    beta_values = [0.1, 0.5, 1.0]
    var_flag = True
    batch_size = 32
    n_epochs = 5
    
    # Create test data
    x_samples = torch.randn(batch_size, x_dim).to(device)
    y_samples = torch.randn(batch_size, y_dim).to(device)
    
    try:
        # Test R_MINE_VAR_v1 training
        model_v1 = R_MINE_VAR_v1(
            x_dim=x_dim, y_dim=y_dim, hidden_size=hidden_size,
            hidden_size_ext=hidden_size_ext, beta_values=beta_values, var_flag=var_flag
        ).to(device)
        
        optimizer_v1 = torch.optim.Adam(model_v1.parameters(), lr=1e-3)
        model_v1.train()
        
        for epoch in range(n_epochs):
            optimizer_v1.zero_grad()
            
            # Create joint and marginal samples
            joint_samples = torch.cat([x_samples, y_samples], dim=-1)
            random_index = torch.randint(batch_size, (batch_size,)).long().to(device)
            y_shuffle = y_samples[random_index]
            marginal_samples = torch.cat([x_samples, y_shuffle], dim=-1)
            
            # Forward pass using mi_est method
            mi_estimate, loss = model_v1.mi_est(x_samples, y_samples, lambda_VR=0.1)
            
            # Backward pass - only if loss is a tensor
            if isinstance(loss, torch.Tensor):
                loss.backward()
                optimizer_v1.step()
            else:
                logger.warning(f"Loss is not a tensor: {type(loss)}, value: {loss}")
            
            if epoch % 2 == 0:
                if isinstance(loss, torch.Tensor):
                    logger.info(f"  Epoch {epoch}: MI = {mi_estimate:.6f}, Loss = {loss.item():.6f}")
                else:
                    logger.info(f"  Epoch {epoch}: MI = {mi_estimate:.6f}, Loss = {loss}")
        
        logger.info("✓ R_MINE_VAR_v1 training completed successfully")
        return True
        
    except Exception as e:
        logger.error(f"✗ Failed to train Rényi MINE: {e}")
        return False


def test_wavshape_renyi_import():
    """Test that the WavShape Rényi integration can be imported."""
    logger.info("Testing WavShape Rényi integration import...")
    
    try:
        # Try to import the main components
        from wavshape_renyi import RenyiDualOptimizationEncoder, RenyiMutualInformationEstimator, RenyiMINEWrapper
        logger.info("✓ WavShape Rényi integration imported successfully")
        return True
        
    except Exception as e:
        logger.error(f"✗ Failed to import WavShape Rényi integration: {e}")
        # Try to import individual components to see what's missing
        try:
            import sys
            sys.path.append('.')
            from src.models import models_to_train
            logger.info("✓ models_to_train imported successfully")
        except Exception as e2:
            logger.error(f"✗ models_to_train import failed: {e2}")
        return False


def main():
    """Run all tests."""
    logger.info("Starting Rényi MINE integration tests...")
    
    tests = [
        ("Rényi MINE Creation", test_renyi_mine_creation),
        ("Rényi MINE Forward Pass", test_renyi_mine_forward),
        ("Rényi MINE Training", test_renyi_mine_training),
        ("WavShape Rényi Import", test_wavshape_renyi_import),
    ]
    
    results = []
    
    for test_name, test_func in tests:
        logger.info(f"\n{'='*50}")
        logger.info(f"Running: {test_name}")
        logger.info(f"{'='*50}")
        
        try:
            success = test_func()
            results.append((test_name, success))
        except Exception as e:
            logger.error(f"Test {test_name} failed with exception: {e}")
            results.append((test_name, False))
    
    # Print summary
    logger.info(f"\n{'='*50}")
    logger.info("TEST SUMMARY")
    logger.info(f"{'='*50}")
    
    passed = 0
    for test_name, success in results:
        status = "PASS" if success else "FAIL"
        logger.info(f"{test_name}: {status}")
        if success:
            passed += 1
    
    logger.info(f"\nPassed: {passed}/{len(results)} tests")
    
    if passed == len(results):
        logger.info("🎉 All tests passed! Rényi MINE integration is working correctly.")
    else:
        logger.warning("⚠️  Some tests failed. Please check the errors above.")


if __name__ == "__main__":
    main()
